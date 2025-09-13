import numpy as np
import torch
import matplotlib.pyplot as plt
import shutil
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

plt.switch_backend('agg')

def reinitialize_model(model, mean=0.0, std=0.02):
    for name, param in model.named_parameters():
        if 'weight' in name:
            nn.init.normal_(param, mean=mean, std=std)
        elif 'bias' in name:
            nn.init.constant_(param, 0.0)

def pad_or_truncate_tensor(embedding, max_padding_lenth, padding_value=0):
    """
    将形状为 (batch_size, num_tokens, feature_dim) 的张量 padding 或截断到 (batch_size, max_padding_lenth, feature_dim)
    
    :param embedding: 原始张量，形状为 (batch_size, num_tokens, feature_dim)
    :param max_padding_lenth: 填充后的目标序列长度
    :param padding_value: 填充时使用的值（默认是0）
    :return: 填充或截断后的张量，形状为 (batch_size, max_padding_lenth, feature_dim)
    """
    batch_size, num_tokens, feature_dim = embedding.shape
    if num_tokens == max_padding_lenth:
        return embedding
    elif num_tokens < max_padding_lenth:
        pad_size = max_padding_lenth - num_tokens
        padded_embedding = F.pad(embedding, (0, 0, 0, pad_size), value=padding_value)  # (padding_left, padding_right, padding_top, padding_bottom)
        return padded_embedding
    else:
        truncated_embedding = embedding[:, :max_padding_lenth, :]  # 截取前 max_padding_lenth 个 tokens
        return truncated_embedding


def adjust_learning_rate(accelerator, optimizer, scheduler, epoch, args, printout=True):
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == 'type3':
        lr_adjust = {epoch: args.learning_rate if epoch < 3 else args.learning_rate * (0.9 ** ((epoch - 3) // 1))}
    elif args.lradj == 'PEMS':
        lr_adjust = {epoch: args.learning_rate * (0.95 ** (epoch // 1))}
    elif args.lradj == 'TST':
        lr_adjust = {epoch: scheduler.get_last_lr()[0]}
    elif args.lradj == 'constant':
        lr_adjust = {epoch: args.learning_rate}
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        if printout:
            if accelerator is not None:
                accelerator.print('Updating learning rate to {}'.format(lr))
            else:
                print('Updating learning rate to {}'.format(lr))
                



class EarlyStopping:
    def __init__(self, accelerator=None, patience=7, verbose=False, delta=0, save_mode=True):
        self.accelerator = accelerator
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.save_mode = save_mode

    def __call__(self, val_loss, model, args, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            if self.save_mode:
                self.save_checkpoint(val_loss, model, args, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.accelerator is None:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            else:
                self.accelerator.print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            if self.save_mode:
                self.save_checkpoint(val_loss, model, args, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, args, path):
        if self.verbose:
            if self.accelerator is not None:
                self.accelerator.print(
                    f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
            else:
                print(
                    f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        if self.accelerator is not None:
            model = self.accelerator.unwrap_model(model)
            torch.save(model.state_dict(), path + '/' + 'checkpoint')
        else:
            torch.save(model.state_dict(), path + '/' + 'checkpoint')
        self.val_loss_min = val_loss


class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class StandardScaler():
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean

def cal_accuracy(y_pred, y_true):
    return np.mean(y_pred == y_true)


def del_files(dir_path):
    shutil.rmtree(dir_path)


def vali(args, accelerator, model, vali_data, vali_loader, criterion, mae_metric):
    assert args.save_series == False
    total_loss = []
    total_mae_loss = []
    model.eval()
    with torch.no_grad():
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
            batch_x = batch_x.float()
            batch_y = batch_y.float()

            # decoder input
            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :])
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1)

            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

            outputs, batch_y = accelerator.gather_for_metrics((outputs, batch_y))

            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, -args.pred_len:, f_dim:]
            batch_y = batch_y[:, -args.pred_len:, f_dim:]

            pred = outputs.detach()
            true = batch_y.detach()

            loss = criterion(pred, true)

            mae_loss = mae_metric(pred, true)

            total_loss.append(loss.item())
            total_mae_loss.append(mae_loss.item())

    total_loss = np.average(total_loss)
    total_mae_loss = np.average(total_mae_loss)

    model.train()
    return total_loss, total_mae_loss


def test(args, model, vali_data, vali_loader, criterion, mae_metric,device=None,return_series=True):
    assert args.save_series == True
    total_loss = []
    total_mae_loss = []
    total_pred = []
    total_true = []
    total_enc_out,total_dec_out_llm,total_dec_out_flatten = [], [], []
    model.eval()
    with torch.no_grad():
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)

            # decoder input
            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).to(device)
            # encoder - decoder
            outputs,enc_out,dec_out_llm,dec_out_flatten = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            
            f_dim = -1 if args.features == 'MS' else 0

            outputs = outputs[:, -args.pred_len:, f_dim:]
            batch_y = batch_y[:, -args.pred_len:, f_dim:]

            pred = outputs.detach()
            true = batch_y.detach()
            loss = criterion(pred, true)
            mae_loss = mae_metric(pred, true)
            total_loss.append(loss.item())
            total_mae_loss.append(mae_loss.item())

            if return_series:
                total_pred.append(pred.cpu().numpy())
                total_true.append(true.cpu().numpy())
                total_enc_out.append(enc_out.to(torch.float16).cpu().numpy())
                total_dec_out_llm.append(dec_out_llm.to(torch.float16).cpu().numpy())
                total_dec_out_flatten.append(dec_out_flatten.to(torch.float16).cpu().numpy())

    total_loss = np.average(total_loss)
    total_mae_loss = np.average(total_mae_loss)

    model.train()
    if return_series:
        total_enc_out = np.concatenate(total_enc_out)
        total_dec_out_llm = np.concatenate(total_dec_out_llm)
        total_dec_out_flatten = np.concatenate(total_dec_out_flatten)
        total_pred_series = np.concatenate(total_pred)
        total_true_series = np.concatenate(total_true)
        return total_loss, total_mae_loss, total_pred_series, total_true_series, total_enc_out, total_dec_out_llm, total_dec_out_flatten
    else:
        return total_loss, total_mae_loss
    
def vali_baseline(args, model, vali_data, vali_loader, criterion, mae_metric,device=None,return_series=False):
    total_loss = []
    total_mae_loss = []
    total_pred = []
    total_true = []
    model.eval()
    with torch.no_grad():
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float()
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)
            # decoder input
            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(device)
            # encoder - decoder
            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            
            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, -args.pred_len:, f_dim:]
            batch_y = batch_y[:, -args.pred_len:, f_dim:].to(device)
            pred = outputs.detach()
            true = batch_y.detach()
            loss = criterion(pred, true)
            mae_loss = mae_metric(pred, true)
            # print(loss)
            total_loss.append(loss.item())
            total_mae_loss.append(mae_loss.item())
            if return_series:
                total_pred.append(pred.cpu().numpy())
                total_true.append(true.cpu().numpy())
                
    total_loss = np.average(total_loss)
    total_mae_loss = np.average(total_mae_loss)
    model.train()
    if return_series:
        total_pred_series = np.concatenate(total_pred)
        total_true_series = np.concatenate(total_true)
        return total_loss, total_mae_loss, total_pred_series, total_true_series
    else:
        return total_loss, total_mae_loss





def load_content(args):
    if 'ETT' in args.data:
        file = 'ETT'
    else:
        file = args.data
    with open('./dataset/prompt_bank/{0}.txt'.format(file), 'r') as f:
        content = f.read()
    return content
