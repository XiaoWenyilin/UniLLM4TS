from math import sqrt

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
from layers.Conv_Blocks import Inception_Block_V1
import torch.fft

from transformers import LlamaConfig, LlamaModel, LlamaTokenizer, GPT2Config, GPT2Model, GPT2Tokenizer, BertConfig, \
    BertModel, BertTokenizer, AutoModelForCausalLM
from layers.Embed_timellm import TokenEmbedding,PatchEmbedding
import transformers
from layers.StandardNorm import Normalize
from peft import LoraConfig, TaskType, get_peft_config, get_peft_model
from utils.tools import pad_or_truncate_tensor,reinitialize_model
import os
from layers.Embed import DataEmbedding
transformers.logging.set_verbosity_error()

class FlattenHead(nn.Module):
    def __init__(self, n_vars, max_lenth,llm_dim, target_window, head_dropout=0, save_series=True):
        super().__init__()
        self.n_vars = n_vars
        self.linear_dllm = nn.Sequential(nn.Linear(llm_dim, llm_dim//4),nn.ReLU())
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear((llm_dim//4)*max_lenth, target_window)
        self.dropout = nn.Dropout(head_dropout)
        self.save_series = save_series
    # save the inner embedding for analysis
    def forward(self, x):
        # batchsize,feature,max_lenth,llm_dim
        x = self.linear_dllm(x)
        x = self.flatten(x)
        if self.save_series:
            x_flatten = x.clone()
            return self.dropout(self.linear(x)),x_flatten
        else:
            x = self.linear(x)
            x = self.dropout(x)
            return x
    
class FlattenHead_cut(nn.Module):
    # 将输出层截断后的预测头
    def __init__(self, n_vars, nf, target_window, head_dropout=0,save_series=True):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)
        self.save_series = save_series

    def forward(self, x):
        x = self.flatten(x)
        if self.save_series:
            x_flatten = x.clone()
            return self.dropout(self.linear(x)),x_flatten
        else:
            x = self.linear(x)
            x = self.dropout(x)
            return x


class Encoder_2DCNN(nn.Module):
    # from TimesNet
    def __init__(self, d_ff, d_model, num_kernels, seq_len, pred_len, k=5):
        super(Encoder_2DCNN, self).__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.k = k
        # parameter-efficient design
        self.conv = nn.Sequential(
            Inception_Block_V1(d_model, d_ff,
                               num_kernels=num_kernels),
            nn.GELU(),
            Inception_Block_V1(d_ff, d_model,
                               num_kernels=num_kernels)
        )
        
    def FFT_for_Period(self, x):
        # [B, T, C]
        xf = torch.fft.rfft(x, dim=1)
        # find period by amplitudes
        frequency_list = abs(xf).mean(0).mean(-1)
        frequency_list[0] = 0
        _, top_list = torch.topk(frequency_list, self.k)
        top_list = top_list.detach().cpu().numpy()
        period = x.shape[1] // top_list
        return period, abs(xf).mean(-1)[:, top_list]
    
    def forward(self, x):
        B, T, N = x.size()
        #batchsize seq_len feature
        period_list, period_weight = self.FFT_for_Period(x.to(torch.float32))
        res = []
        for i in range(self.k):
            period = period_list[i]
            # padding
            if (self.seq_len) % period != 0:
                length = (((self.seq_len) // period) + 1) * period
                padding = torch.zeros_like(x[:, : (length - self.seq_len), :])
                out = torch.cat([x, padding], dim=1)
            else:
                length = self.seq_len
                out = x
            # reshape
            out = out.reshape(B, length // period, period,N).permute(0, 3, 1, 2).contiguous()
            # 2D conv: from 1d Variation to 2d Variation
            out = self.conv(out)
            # reshape back
            out = out.permute(0, 2, 3, 1).reshape(B, -1, N)
            res.append(out[:, :(self.seq_len), :])
        res = torch.stack(res, dim=-1)
        # adaptive aggregation
        period_weight = F.softmax(period_weight, dim=1)
        period_weight = period_weight.unsqueeze(1).unsqueeze(1).repeat(1, T, N, 1).to(x.dtype)
        res = torch.sum(res * period_weight, -1)
        # residual connection
        res = res + x
        return res

class Encoder_Transformer(nn.Module):
    def __init__(self, input_dim, hidden_dim=768, num_heads=12, num_encoder_layers=1):
        super(Encoder_Transformer, self).__init__()
        self.linear = nn.Linear(input_dim, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)        

    def forward(self, x):
        B = x.shape[0]
        x = self.linear(x)
        x = self.transformer_encoder(x.transpose(0, 1)).transpose(0, 1)

        return x


class Model(nn.Module):

    def __init__(self, configs, patch_len=16, stride=8):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.llm_model_name = configs.llm_model
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.d_ff = configs.d_ff
        self.top_k = 5
        self.llm_dim = configs.llm_dim
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.alignment_type = configs.alignment_type # Linear,Transformer,Reprogramming
        self.llm_parameters_type = configs.llm_parameters_type # Frozen,ParametersFinetune;LoRAFinetune
        self.using_prompt = configs.using_prompt
        self.output_hidden_cut = configs.output_hidden_cut
        self.max_padding_lenth = configs.max_padding_lenth
        self.without_llm_model = configs.without_llm_model
        self.reset_llm_parameters = configs.reset_llm_parameters
        self.data_type = configs.data_type
        # 是否保存中间变量
        self.save_series = configs.save_series

        if not self.without_llm_model or self.using_prompt:
            # get llm model
            if self.llm_model_name == 'LLAMA':
                llama_path = 'llama-7b/'
                self.llama_config = LlamaConfig.from_pretrained(os.path.join(configs.llm_model_path, llama_path))
                # self.llama_config = LlamaConfig.from_pretrained('huggyllama/llama-7b')
                self.llama_config.num_hidden_layers = configs.llm_layers
                self.llama_config.output_attentions = True
                self.llama_config.output_hidden_states = True
                try:
                    self.llm_model = LlamaModel.from_pretrained(
                        # "huggyllama/llama-7b",
                        os.path.join(configs.llm_model_path, llama_path),
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.llama_config,
                        # load_in_4bit=True
                    )
                except EnvironmentError:  # downloads model from HF is not already done
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = LlamaModel.from_pretrained(
                        # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                        'huggyllama/llama-7b',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.llama_config,
                        # load_in_4bit=True
                    )
                try:
                    self.tokenizer = LlamaTokenizer.from_pretrained(
                        # "huggyllama/llama-7b",
                        os.path.join(configs.llm_model_path, llama_path,'tokenizer.model'),
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except EnvironmentError:  # downloads the tokenizer from HF if not already done
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = LlamaTokenizer.from_pretrained(
                        # "/data/coding/LLMs4TS/LLMModel/llama-7b/tokenizer.model",
                        'huggyllama/llama-7b',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif self.llm_model_name == 'GPT2':
                gpt2_path = 'gpt2/'
                self.gpt2_config = GPT2Config.from_pretrained(os.path.join(configs.llm_model_path, gpt2_path))

                self.gpt2_config.num_hidden_layers = configs.llm_layers
                self.gpt2_config.output_attentions = True
                self.gpt2_config.output_hidden_states = True
                try:
                    self.llm_model = GPT2Model.from_pretrained(
                        os.path.join(configs.llm_model_path, gpt2_path),
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.gpt2_config,
                    )
                except EnvironmentError:  # downloads model from HF is not already done
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.gpt2_config,
                    )

                try:
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        os.path.join(configs.llm_model_path, gpt2_path),
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except EnvironmentError:  # downloads the tokenizer from HF if not already done
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif self.llm_model_name == 'BERT':
                bert_path = 'Bert/'
                self.bert_config = BertConfig.from_pretrained(os.path.join(configs.llm_model_path, bert_path))

                self.bert_config.num_hidden_layers = configs.llm_layers
                self.bert_config.output_attentions = True
                self.bert_config.output_hidden_states = True
                try:
                    self.llm_model = BertModel.from_pretrained(
                        os.path.join(configs.llm_model_path, bert_path),
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.bert_config,
                    )
                except EnvironmentError:  # downloads model from HF is not already done
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = BertModel.from_pretrained(
                        'google-bert/bert-base-uncased',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.bert_config,
                    )
                try:
                    self.tokenizer = BertTokenizer.from_pretrained(
                        os.path.join(configs.llm_model_path, bert_path),
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except EnvironmentError:  # downloads the tokenizer from HF if not already done
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = BertTokenizer.from_pretrained(
                        'google-bert/bert-base-uncased',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif self.llm_model_name == 'Timer':
                assert configs.alignment_type!='String' and configs.alignment_type!='CrossAttention'
                timer_path = 'Timer/'
                self.timer_config = AutoModelForCausalLM.from_pretrained(os.path.join(configs.llm_model_path, timer_path), trust_remote_code=True)
                self.llm_model = AutoModelForCausalLM.from_pretrained(
                    os.path.join(configs.llm_model_path, timer_path), 
                    trust_remote_code=True, 
                    local_files_only=True, 
                    config=self.timer_config)
            else:
                raise Exception('LLM model is not defined')

            if self.llm_model_name != 'Timer':
                if self.tokenizer.eos_token:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                else:
                    pad_token = '[PAD]'
                    self.tokenizer.add_special_tokens({'pad_token': pad_token})
                    self.tokenizer.pad_token = pad_token

            # different llm parameter type: Frozen,ParametersFinetune;LoRAFinetune
            if self.llm_parameters_type=='Frozen':
                for param in self.llm_model.parameters():
                    param.requires_grad = False
            elif self.llm_parameters_type=='ParametersFinetune':
                for i, (name, param) in enumerate(self.llm_model.named_parameters()):
                    if 'ln' in name or 'wpe' in name:
                        param.requires_grad = True
                    else:
                        param.requires_grad = False
            elif self.llm_parameters_type=='LoRAFinetune':
                # Lora config
                peft_config = LoraConfig(
                    # task_type=TaskType.CAUSAL_LM, 
                    # inference_mode=False, 
                    r=configs.r,
                    lora_alpha=configs.lora_alpha,
                    lora_dropout=configs.lora_dropout,
                    # target_modules=["query", "value"]
                )
                # 在我们这个实验中LoRA里也会Finetune部分参数（参考TEMPO和CALF的实验设置）
                self.llm_model = get_peft_model(self.llm_model, peft_config)
                for i, (name, param) in enumerate(self.llm_model.named_parameters()):
                    if 'ln' in name or 'wpe' in name or 'lora' in name:
                        param.requires_grad = True
                    else:
                        param.requires_grad = False
            elif self.llm_parameters_type == 'Activate':
                for param in self.llm_model.parameters():
                    param.requires_grad = True
            else:
                raise NotImplementedError
            
            if self.reset_llm_parameters:
                reinitialize_model(self.llm_model,mean=0.0, std=0.006)

        if configs.prompt_domain:
            self.description = configs.content
        else:
            self.description = ''

        # CrossAttention Linear Transformer String
        if self.alignment_type=='CrossAttention':
            self.word_embeddings = self.llm_model.get_input_embeddings().weight
            self.vocab_size = self.word_embeddings.shape[0]
            self.num_tokens = 1000
            self.mapping_layer = nn.Linear(self.vocab_size, self.num_tokens)
            self.reprogramming_layer = ReprogrammingLayer(configs.d_model, configs.n_heads, self.d_ff, self.llm_dim)
            #patch
            self.patch_nums = int((configs.seq_len - self.patch_len) / self.stride + 2)
            self.head_nf = self.d_ff * self.patch_nums
        elif self.alignment_type=='Linear':
            self.in_layer = nn.Linear(configs.d_model, configs.llm_dim)
            #patch
            self.patch_nums = int((configs.seq_len - self.patch_len) / self.stride + 2)
            self.head_nf = self.d_ff * self.patch_nums
        elif self.alignment_type=='CNN_wopatch':
            self.in_layer = DataEmbedding(1, configs.llm_dim)
        elif self.alignment_type=='Transformer':
            self.in_layer = Encoder_Transformer(configs.d_model, hidden_dim=configs.llm_dim)
            #patch
            self.patch_nums = int((configs.seq_len - self.patch_len) / self.stride + 2)
            self.head_nf = self.d_ff * self.patch_nums
        elif self.alignment_type=='CNN':
            self.token_embedding = TokenEmbedding(configs.enc_in, configs.d_model)
            self.in_layer = Encoder_2DCNN(configs.d_ff,configs.enc_in,configs.num_kernels,self.seq_len,self.pred_len,configs.k)
            self.in_layer_linear = nn.Linear(configs.d_model, configs.llm_dim)
            #patch
            self.patch_nums = int((configs.seq_len - self.patch_len) / self.stride + 2)
            self.head_nf = self.d_ff * self.patch_nums
        elif self.alignment_type=='String':
            # none patch
            self.head_nf = self.d_ff * configs.seq_len         
        else:
            raise NotImplementedError
        
        self.dropout = nn.Dropout(configs.dropout)

        self.patch_encoding = PatchEmbedding(
            configs.d_model, self.patch_len, self.stride, configs.dropout)
        
        if configs.llm_cut:
            assert not self.without_llm_model
            self.llm_model.h = self.llm_model.h[:configs.llm_layer_cut]
           
        if self.output_hidden_cut:
            self.output_projection = FlattenHead_cut(configs.enc_in, self.head_nf, self.pred_len,
                                                 head_dropout=configs.dropout,save_series=self.save_series)
        else:
            self.output_projection = FlattenHead(configs.enc_in, self.max_padding_lenth,self.llm_dim, self.pred_len,
                                                 head_dropout=configs.dropout,save_series=self.save_series)

        self.normalize_layers = Normalize(configs.enc_in, affine=False)

        # TODO: 是否将时间序列数据和文本分开通过LLM后聚合
        # self.post_cat_ts_prompt = configs.post_cat_ts_prompt

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.save_series:
            if self.alignment_type == 'String':
                dec_out,enc_out,dec_out_llm,dec_out_flatten = self.forecast_with_string(x_enc, x_mark_enc, x_dec, x_mark_dec)
            else:
                dec_out,enc_out,dec_out_llm,dec_out_flatten = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            dec_out = dec_out[:, -self.pred_len:, :]
            return dec_out,enc_out,dec_out_llm,dec_out_flatten
        else:
            if self.alignment_type == 'String':
                dec_out = self.forecast_with_string(x_enc, x_mark_enc, x_dec, x_mark_dec)
            else:
                dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            dec_out = dec_out[:, -self.pred_len:, :]
            return dec_out

    def forecast_with_string(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        assert self.alignment_type == 'String'
        x_enc = self.normalize_layers(x_enc, 'norm')
        if self.data_type == 'bfloat16':
            x_enc = x_enc.to(torch.bfloat16)

        B, T, N = x_enc.size()
        x_enc = x_enc.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)

        # 向量化生成提示
        x_enc_rounded = torch.round(x_enc * 1000) / 1000  # 保留3位小数
        x_enc_str = [' '.join(map(str, tensor.squeeze().tolist())) for tensor in x_enc_rounded]
        prompt = [f"Forecast the next {self.pred_len} steps given the previous {self.seq_len} steps Series: {s};" for s in x_enc_str]
        prompt = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=self.seq_len * 2).input_ids.to(x_enc.device)

        prompt_embeddings = self.llm_model.get_input_embeddings()(prompt)
        if self.save_series:
            enc_out = prompt_embeddings.clone()
            enc_out = enc_out[:, -self.pred_len:, :]
        dec_out = self.llm_model(inputs_embeds=prompt_embeddings).last_hidden_state
        
        if self.output_hidden_cut:
            dec_out = dec_out[:, :, :self.d_ff] #batchsize*feature,num_tokens,d_ff
            dec_out = torch.reshape(
                dec_out, (-1, N, dec_out.shape[-2], dec_out.shape[-1]))
            dec_out = dec_out.permute(0, 1, 3, 2).contiguous()
            dec_out_llm = dec_out.clone()
            if self.save_series:
                dec_out,dec_out_flatten = self.output_projection(dec_out[:, :, :, -T:])
            else:
                dec_out = self.output_projection(dec_out[:, :, :, -T:])
        else:
            #batchsize*feature,num_tokens,hidden_dim_llm
            dec_out = pad_or_truncate_tensor(embedding=dec_out,max_padding_lenth=self.max_padding_lenth,padding_value=0)
            # batchsize*feature, 256, 768
            dec_out = torch.reshape(
                dec_out, (-1, N, dec_out.shape[-2], dec_out.shape[-1])).contiguous()
            if self.save_series:
                dec_out_llm = dec_out.clone()
                dec_out,dec_out_flatten = self.output_projection(dec_out)
            else:
                dec_out = self.output_projection(dec_out)

        dec_out = dec_out.permute(0, 2, 1).contiguous()
        dec_out = self.normalize_layers(dec_out, 'denorm')
        if self.save_series:
            return dec_out,enc_out,dec_out_llm,dec_out_flatten
        else:
            return dec_out


    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # normalize
        x_enc = self.normalize_layers(x_enc, 'norm')
        B, T, N = x_enc.size()
        x_enc = x_enc.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)
        if self.using_prompt:
            x_enc = x_enc.to(torch.float32)
            # generate prompt
            min_values = torch.round(torch.min(x_enc, dim=1)[0] * 1000) / 1000
            max_values = torch.round(torch.max(x_enc, dim=1)[0] * 1000) / 1000
            medians = torch.round(torch.median(x_enc, dim=1).values * 1000) / 1000
            lags = self.calcute_lags(x_enc)
            trends = x_enc.diff(dim=1).sum(dim=1)
            prompt = []
            for b in range(x_enc.shape[0]):
                min_values_str = str(min_values[b].tolist()[0])
                max_values_str = str(max_values[b].tolist()[0])
                median_values_str = str(medians[b].tolist()[0])
                lags_values_str = str(lags[b].tolist())
                prompt_ = (
                    f"<|start_prompt|>Dataset description: {self.description}"
                    f"Task description: forecast the next {str(self.pred_len)} steps given the previous {str(self.seq_len)} steps information; "
                    "Input statistics: "
                    f"min value {min_values_str}, "
                    f"max value {max_values_str}, "
                    f"median value {median_values_str}, "
                    f"the trend of input is {'upward' if trends[b] > 0 else 'downward'}, "
                    f"top 5 lags are : {lags_values_str}<|<end_prompt>|>"
                )
                prompt.append(prompt_)
            prompt = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=1024).input_ids.to(x_enc.device)
            prompt_embeddings = self.llm_model.get_input_embeddings()(prompt)  # (batch, prompt_token, dim)
            # print(f'prompt embedding size:{prompt_embeddings.shape}')

        if self.data_type == 'bfloat16':
            x_enc = x_enc.to(torch.bfloat16)
        
        if self.alignment_type=='CrossAttention':
            x_enc = x_enc.reshape(B, N, T).contiguous()
            enc_out, n_vars = self.patch_encoding(x_enc) #(batch_size * feature, num_patches, d_model)
            source_embeddings = self.mapping_layer(self.word_embeddings.permute(1, 0)).permute(1, 0)
            enc_out = self.reprogramming_layer(enc_out, source_embeddings, source_embeddings)
        elif self.alignment_type=='Linear' or self.alignment_type=='Transformer':
            x_enc = x_enc.reshape(B, N, T).contiguous()
            enc_out, n_vars = self.patch_encoding(x_enc) #(batch_size * feature, num_patches, d_model)
            # print(enc_out.shape)
            enc_out = self.in_layer(enc_out)
        elif self.alignment_type=='CNN':
            # 第一种做法，CNN+Patch
            x_enc = x_enc.reshape(B, N, T)
            x_enc = x_enc.permute(0, 2, 1).contiguous() #B T N
            x_enc = self.in_layer(x_enc) #B T N
            x_enc = x_enc.permute(0, 2, 1).contiguous() #B N T
            enc_out, n_vars = self.patch_encoding(x_enc) #(batch_size * feature, num_patches, d_model)
            enc_out = self.in_layer_linear(enc_out) #(batch_size * feature, num_patches, d_llm)
        elif self.alignment_type=='CNN_wopatch':
            enc_out = self.in_layer(x_enc) # B*n_vars T d_llm
            n_vars = N

        else:
            raise NotImplementedError

        if self.using_prompt:
            if self.without_llm_model:# 数值和文本prompt分开建模
                pass
            else:
                enc_out = torch.cat([prompt_embeddings, enc_out], dim=1)

        if self.without_llm_model: # Are Language Models Actually Useful for Time Series Forecasting?
            if self.using_prompt:# 数值和文本prompt分开建模
                dec_out_prompt = self.llm_model(inputs_embeds=prompt_embeddings).last_hidden_state
                dec_out = torch.cat([dec_out_prompt, enc_out], dim=1)
            else:
                dec_out = enc_out.clone()
        elif self.llm_model_name == 'Timer':
            dec_out = self.llm_model(inputs_embeds=enc_out,output_hidden_states=True).hidden_states[-1]
        else:
            dec_out = self.llm_model(inputs_embeds=enc_out).last_hidden_state

        # assert enc_out.shape == dec_out.shape

        if self.output_hidden_cut:
            dec_out = dec_out[:, :, :self.d_ff] #batchsize*feature,num_tokens,d_ff
            dec_out = torch.reshape(
                dec_out, (-1, n_vars, dec_out.shape[-2], dec_out.shape[-1]))
            dec_out = dec_out.permute(0, 1, 3, 2).contiguous()
            if self.save_series:
                dec_out_llm = dec_out.clone()
                dec_out,dec_out_flatten = self.output_projection(dec_out[:, :, :, -self.patch_nums:])
            else:
                dec_out = self.output_projection(dec_out[:, :, :, -self.patch_nums:])
        else:
            #batchsize*feature,num_tokens,hidden_dim_llm
            dec_out = pad_or_truncate_tensor(embedding=dec_out,max_padding_lenth=self.max_padding_lenth,padding_value=0)

            dec_out = torch.reshape(
                dec_out, (-1, n_vars, dec_out.shape[-2], dec_out.shape[-1])).contiguous()

            # save the inner embedding for analysis
            if self.save_series:
                dec_out_llm = dec_out.clone()
                dec_out,dec_out_flatten = self.output_projection(dec_out)
            else:
                dec_out = self.output_projection(dec_out)

        dec_out = dec_out.permute(0, 2, 1).contiguous()
        dec_out = self.normalize_layers(dec_out, 'denorm')

        if self.using_prompt:
            enc_out = enc_out[:, -self.pred_len:, :]
        if self.save_series:
            return dec_out,enc_out,dec_out_llm,dec_out_flatten
        else:
            return dec_out

    def calcute_lags(self, x_enc):
        q_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        k_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, dim=-1)
        mean_value = torch.mean(corr, dim=1)
        _, lags = torch.topk(mean_value, self.top_k, dim=-1)
        return lags


class ReprogrammingLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_keys=None, llm_dim=None, attention_dropout=0.1):
        super(ReprogrammingLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)

        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(llm_dim, d_keys * n_heads)
        self.value_projection = nn.Linear(llm_dim, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, llm_dim)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_embedding, source_embedding, value_embedding):
        B, L, _ = target_embedding.shape
        S, _ = source_embedding.shape
        H = self.n_heads

        target_embedding = self.query_projection(target_embedding).view(B, L, H, -1)
        source_embedding = self.key_projection(source_embedding).view(S, H, -1)
        value_embedding = self.value_projection(value_embedding).view(S, H, -1)

        out = self.reprogramming(target_embedding, source_embedding, value_embedding)

        out = out.reshape(B, L, -1)

        return self.out_projection(out)

    def reprogramming(self, target_embedding, source_embedding, value_embedding):
        B, L, H, E = target_embedding.shape

        scale = 1. / sqrt(E)

        scores = torch.einsum("blhe,she->bhls", target_embedding, source_embedding)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        reprogramming_embedding = torch.einsum("bhls,she->blhe", A, value_embedding)

        return reprogramming_embedding
