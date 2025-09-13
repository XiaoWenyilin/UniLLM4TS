import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
import math
from torch.nn.utils.rnn import pad_sequence
from torch.nn.utils.rnn import pack_padded_sequence as pack
from torch.nn.utils.rnn import pad_packed_sequence as unpack

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.enc_in = configs.enc_in
        self.pred_len = configs.pred_len
        self.task_name = configs.task_name
        self.d_model = configs.d_model
        self.batch_size = configs.batch_size
        self.c_out = configs.c_out
        self.e_layers = configs.e_layers

        self.dropout = nn.Dropout(configs.dropout)
        self.activation = nn.ReLU() if configs.activation == "relu" else nn.GELU()
        self.rnn = nn.LSTM(configs.enc_in, 
                           configs.d_model, 
                           num_layers=self.e_layers, 
                           batch_first=True, 
                           dropout=configs.dropout if self.e_layers>1 else 0)
        self.layernorm_rnn = nn.LayerNorm(configs.d_model)
        self.fc_out = nn.Sequential(
            nn.Linear(configs.d_model, configs.d_model//2),
            nn.LayerNorm(configs.d_model//2),  # 添加归一化层
            self.activation,
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_model//2, configs.c_out)
        )

    
    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        hidden_states,_ = self.rnn(x_enc)
        last_hidden = hidden_states[:, -1, :]
        dec_out = self.fc_out(self.dropout(self.layernorm_rnn(last_hidden)))
        return dec_out.unsqueeze(1)
    
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]  # [B, L, D]