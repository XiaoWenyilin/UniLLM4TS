# From Time-LLM


import argparse
import torch
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate import DistributedDataParallelKwargs
from torch import nn, optim
from torch.optim import lr_scheduler
from tqdm import tqdm
import logging
import traceback
from models import Autoformer, DLinear, UniTSLLM, Transformer
from data_provider.data_factory import data_provider
import time
import random
import numpy as np
import os
os.environ['CURL_CA_BUNDLE'] = ''
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"
from utils.tools import del_files, EarlyStopping, adjust_learning_rate, vali, load_content
parser = argparse.ArgumentParser()
import warnings
warnings.filterwarnings("ignore")

# basic config
parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                    help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
parser.add_argument('--model_comment', type=str, required=True, default='none', help='prefix when saving test results')
parser.add_argument('--model', type=str, required=True, default='UniTSLLM',help='model name')
parser.add_argument('--seed', type=int, default=2021, help='random seed')

# data loader
parser.add_argument('--data', type=str, required=True, default='ETTm1', help='dataset type')
parser.add_argument('--root_path', type=str, default='./dataset', help='root path of the data file')
parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
parser.add_argument('--features', type=str, default='M',
                    help='forecasting task, options:[M, S, MS]; '
                         'M:multivariate predict multivariate, S: univariate predict univariate, '
                         'MS:multivariate predict univariate')
parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
parser.add_argument('--loader', type=str, default='modal', help='dataset type')
parser.add_argument('--freq', type=str, default='h',
                    help='freq for time features encoding, '
                         'options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], '
                         'you can also use more detailed freq like 15min or 3h')
parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')
parser.add_argument('--augmentation_ratio', type=int, default=0, help='augmentation_ratio')

# forecasting task
parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
parser.add_argument('--label_len', type=int, default=48, help='start token length')
parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')

# model define
parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
parser.add_argument('--c_out', type=int, default=7, help='output size')
parser.add_argument('--d_model', type=int, default=16, help='dimension of model')
parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
parser.add_argument('--d_ff', type=int, default=32, help='dimension of fcn')
parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
parser.add_argument('--factor', type=int, default=1, help='attn factor')
parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
parser.add_argument('--embed', type=str, default='timeF',
                    help='time features encoding, options:[timeF, fixed, learned]')
parser.add_argument('--activation', type=str, default='gelu', help='activation')
parser.add_argument('--output_attention', action='store_true', help='whether to output attention in encoder')
parser.add_argument('--patch_len', type=int, default=16, help='patch length')
parser.add_argument('--num_kernels', type=int, default=6, help='CNN encoder kernels')
parser.add_argument('--k', type=int, default=5, help='TimesBlock for CNN encoder')
parser.add_argument('--stride', type=int, default=8, help='stride')
parser.add_argument('--using_prompt', type=int, default=1, help='')
parser.add_argument('--prompt_domain', type=int, default=0, help='')
parser.add_argument('--llm_model_path', type=str, default='/data/coding/LLMs4TS/LLMModel/', help='LLM model path')
parser.add_argument('--llm_model', type=str, default='LLAMA', help='LLM model') # LLAMA, GPT2, BERT, Timer
parser.add_argument('--llm_dim', type=int, default='4096', help='LLM model dimension')# LLama7b:4096; GPT2-small:768; BERT-base:768，Timer:1024
parser.add_argument('--llm_cut', type=int, default=0, help='')
parser.add_argument('--llm_layer_cut', type=int, default=0, help='the layers number for llm cut')
parser.add_argument('--llm_layers', type=int, default=6)
parser.add_argument('--alignment_type', type=str, default='CrossAttention', help='LLM alignment type') # CrossAttention,Linear,Transformer,String
parser.add_argument('--llm_parameters_type', type=str, default='Frozen', help='LLM paramerters type') # Frozen,ParametersFinetune,LoRAFinetune
parser.add_argument('--output_hidden_cut', type=int, default=0, help='if cut the output embedding')
parser.add_argument('--without_llm_model', type=int, default=0, help='if run without llm') #Are Language Models Actually Useful for Time Series Forecasting?
parser.add_argument('--reset_llm_parameters', type=int, default=0, help='if reset llm parameters') #将LLM参数设为正态分布(0,0.006)
parser.add_argument('--max_padding_lenth', type=int, default=256, help='padding the output hiddenstate token number')

# lora
parser.add_argument('--r', type=int, default=8)
parser.add_argument('--lora_alpha', type=int, default=32)
parser.add_argument('--lora_dropout', type=float, default=0.1)

# optimization
parser.add_argument('--num_workers', type=int, default=4, help='data loader num workers')
parser.add_argument('--itr', type=int, default=1, help='experiments times')
parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
parser.add_argument('--align_epochs', type=int, default=10, help='alignment epochs')
parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
parser.add_argument('--eval_batch_size', type=int, default=8, help='batch size of model evaluation')
parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
parser.add_argument('--des', type=str, default='test', help='exp description')
parser.add_argument('--loss', type=str, default='MSE', help='loss function')
parser.add_argument('--lradj', type=str, default='type3', help='adjust learning rate')
parser.add_argument('--pct_start', type=float, default=0.2, help='pct_start')
parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)
parser.add_argument('--percent', type=int, default=100)

# acclerator
parser.add_argument('--data_type', type=str, default='bfloat16', help='data type')
parser.add_argument('--save_series', action='store_true', help='get embedding for analysis', default=False)

def run(args,accelerator,setting):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_data, train_loader = data_provider(args, 'train')
    vali_data, vali_loader = data_provider(args, 'val')
    test_data, test_loader = data_provider(args, 'test')

    model = UniTSLLM.Model(args).float()

    path = os.path.join(args.checkpoints,setting)# unique checkpoint saving path
    if not os.path.exists(path) and accelerator.is_local_main_process:
        os.makedirs(path)
    checkpoint_path = os.path.join(path, 'checkpoint')

    if args.using_prompt and args.prompt_domain: # using text prompt
        args.content = load_content(args)
    else:
        args.content = ''

    train_steps = len(train_loader)
    early_stopping = EarlyStopping(accelerator=accelerator, patience=args.patience)

    trained_parameters = []
    for p in model.parameters():
        if p.requires_grad is True:
            trained_parameters.append(p)
    model_optim = optim.Adam(trained_parameters, lr=args.learning_rate)

    if args.lradj == 'COS':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(model_optim, T_max=20, eta_min=1e-8)
    else:
        scheduler = lr_scheduler.OneCycleLR(optimizer=model_optim,
                                            steps_per_epoch=train_steps,
                                            pct_start=args.pct_start,
                                            epochs=args.train_epochs,
                                            max_lr=args.learning_rate)
    # loss
    criterion = nn.MSELoss()
    mae_metric = nn.L1Loss()

    # accerlator data preparation
    train_loader, vali_loader, test_loader, model, model_optim, scheduler = accelerator.prepare(
        train_loader, vali_loader, test_loader, model, model_optim, scheduler)

    if args.use_amp:
        scaler = torch.amp.GradScaler("cuda")

    accelerator.print('start training')

    for epoch in range(args.train_epochs):
        train_loss = []
        model.train()

        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
            model_optim.zero_grad()

            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(accelerator.device)

            # encoder - decoder
            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, -args.pred_len:, f_dim:]
            batch_y = batch_y[:, -args.pred_len:, f_dim:]
            loss = criterion(outputs, batch_y)
            train_loss.append(loss.item())

            if (i + 1) % 100 == 0:
                accelerator.print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))

            accelerator.backward(loss)
            model_optim.step()

            if args.lradj == 'TST':
                adjust_learning_rate(accelerator, model_optim, scheduler, epoch + 1, args, printout=False)
                scheduler.step()

        torch.cuda.empty_cache()
        train_loss = np.average(train_loss)
        vali_loss, vali_mae_loss = vali(args, accelerator, model, vali_data, vali_loader, criterion, mae_metric)
        test_loss, test_mae_loss = vali(args, accelerator, model, test_data, test_loader, criterion, mae_metric)
        accelerator.print(
            "Epoch: {0} | Train Loss: {1:.7f} Vali Loss: {2:.7f} Test Loss: {3:.7f} MAE Loss: {4:.7f}".format(
                epoch + 1, train_loss, vali_loss, test_loss, test_mae_loss))

        early_stopping(vali_loss, model, args, path)
        if early_stopping.early_stop:
            accelerator.print("Early stopping")
            break

        if args.lradj != 'TST':
            if args.lradj == 'COS':
                scheduler.step()
                accelerator.print("lr = {:.10f}".format(model_optim.param_groups[0]['lr']))
            else:
                if epoch == 0:
                    args.learning_rate = model_optim.param_groups[0]['lr']
                    accelerator.print("lr = {:.10f}".format(model_optim.param_groups[0]['lr']))
                adjust_learning_rate(accelerator, model_optim, scheduler, epoch + 1, args, printout=True)
        else:
            accelerator.print('Updating learning rate to {}'.format(scheduler.get_last_lr()[0]))

    accelerator.wait_for_everyone()
    if accelerator.is_local_main_process:
        logging.info(f'exp {args.model_comment}:{setting}, finished! ')
        result_string = f"exp {args.model_comment}:{setting}, epochs: {epoch + 1}, MSE:{test_loss}, MAE:{test_mae_loss} \n"
        logging.info(result_string)
        with open(f'./result/result_{setting}.txt', 'a', encoding='utf-8') as file:
            file.write(f"f'mse:{test_loss},mae:{test_mae_loss}")

if __name__ == '__main__':

    args = parser.parse_args()
    # setting record of experiments
    setting = (
        f"{args.task_name}_{args.model_id}_dropllm{args.without_llm_model}_resetllm{args.reset_llm_parameters}_{args.llm_model}_"
        f"{args.llm_dim}_{args.alignment_type}_{args.llm_parameters_type}_"
        f"usep{args.using_prompt}_llmc{args.llm_cut}_{args.llm_layer_cut}_outc{args.output_hidden_cut}_outp{args.max_padding_lenth}_"
        f"{args.features}_{args.seq_len}_{args.label_len}_{args.pred_len}_dm{args.d_model}_nh{args.n_heads}_el{args.e_layers}_"
        f"dl{args.d_layers}_df{args.d_ff}_{args.factor}_{args.embed}_lr{args.lradj}_{args.seed}"
    )

    args.model_comment = f'{args.model_comment}_{args.seed}'
    logging.basicConfig(
        level=logging.INFO,
        filename=f'./logs/log_{args.model_comment}',
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    result_save_file = f'./result/result_{setting}.txt'
    print(result_save_file)

    if os.path.exists(result_save_file):
        print(f'{result_save_file} already exitsed!')
    else:
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        deepspeed_plugin = DeepSpeedPlugin(hf_ds_config='./ds_config_zero2.json')
        accelerator = Accelerator(kwargs_handlers=[ddp_kwargs], deepspeed_plugin=deepspeed_plugin)
        try:
            run(args,accelerator,setting)
        except Exception as e:
            logging.error("An error occurred: %s", e)
            logging.error(setting)
            logging.error(traceback.format_exc())
    
