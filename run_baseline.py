import argparse
import torch
from torch import nn, optim
from torch.optim import lr_scheduler
from tqdm import tqdm
import logging
import traceback
import sys
sys.path.append('/data/coding/AnalysisLLM4TS-main')
from models import RNN, TimeXer,LightTS,Crossformer,Autoformer, DLinear, Transformer, FEDformer, iTransformer, PatchTST, TimesNet, TSMixer, DecoderOnlyAutoformer, EncoderOnlyAutoformer

from data_provider.data_factory import data_provider
import time
import random
import numpy as np
import os

os.environ['CURL_CA_BUNDLE'] = ''
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"

from utils.tools import del_files, EarlyStopping, adjust_learning_rate, load_content
from utils.tools import vali_baseline as vali

parser = argparse.ArgumentParser()

# basic config
parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                    help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
parser.add_argument('--model_comment', type=str, required=True, default='none', help='prefix when saving test results')
parser.add_argument('--model', type=str, required=True, default='EncAutoformer',
                    help='model name, options: [Autoformer, DLinear, UniTSLLM]')
parser.add_argument('--seed', type=int, default=2021, help='random seed')
parser.add_argument('--use_gpu', type=int, default=1, help='if use gpu')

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
parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
parser.add_argument('--down_sampling_method', type=str, default=None,
                    help='down sampling method, only support avg, max, conv')
parser.add_argument('--seg_len', type=int, default=96,
                    help='the length of segmen-wise iteration of SegRNN')
# forecasting task
parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
parser.add_argument('--label_len', type=int, default=48, help='start token length')
parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')

# model define
parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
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
parser.add_argument('--stride', type=int, default=8, help='stride')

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

# analysis experiments
parser.add_argument('--save_series', type=int, default=0, help='save the output series')

def run(args,setting):
    for ii in range(args.itr):
        if args.use_gpu:
            if torch.cuda.is_available():
                n_gpu = torch.cuda.device_count()
                logging.info(f'number of gpu: {n_gpu},cuda name: {torch.cuda.get_device_name(0)},GPU is on')
            else:
                logging.info('GPU is off')
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device("cpu")

        train_data, train_loader = data_provider(args, 'train')
        vali_data, vali_loader = data_provider(args, 'val')
        test_data, test_loader = data_provider(args, 'test')
        # Autoformer, DLinear, Transformer, FEDformer, iTransformer, PatchTST, TimesNet, TSMixer
        if args.model == 'Transformer':
            model = Transformer.Model(args).float().to(device)
        elif args.model == 'DLinear':
            model = DLinear.Model(args).float().to(device)
        elif args.model == 'Autoformer':
            model = Autoformer.Model(args).float().to(device)
        elif args.model == 'FEDformer':
            model = FEDformer.Model(args).float().to(device)
        elif args.model == 'iTransformer':
            model = iTransformer.Model(args).float().to(device)
        elif args.model == 'PatchTST':
            model = PatchTST.Model(args).float().to(device)
        elif args.model == 'TimesNet':
            model = TimesNet.Model(args).float().to(device)
        elif args.model == 'TSMixer':
            model = TSMixer.Model(args).float().to(device)
        elif args.model == 'DecAutoformer':
            model = DecoderOnlyAutoformer.Model(args).float().to(device)
        elif args.model == 'EncAutoformer':
            model = EncoderOnlyAutoformer.Model(args).float().to(device)
        elif args.model == 'Crossformer':
            model = Crossformer.Model(args).float().to(device)
        elif args.model == 'LightTS':
            model = LightTS.Model(args).float().to(device)
        elif args.model == 'TimeXer':
            model = TimeXer.Model(args).float().to(device)
        elif args.model == 'RNN':
            model = RNN.Model(args).float().to(device)
        else:
            raise NotImplementedError
        path = os.path.join(args.checkpoints,setting + '-' + args.model_comment)  # unique checkpoint saving path
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(accelerator=None, patience=args.patience)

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

        criterion = nn.MSELoss()
        mae_metric = nn.L1Loss()

        if args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(args.train_epochs):
            iter_count = 0
            train_loss = []

            model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in tqdm(enumerate(train_loader)):
                iter_count += 1
                model_optim.zero_grad()

                batch_x = batch_x.float().to(device)
                batch_y = batch_y.float().to(device)
                batch_x_mark = batch_x_mark.float().to(device)
                batch_y_mark = batch_y_mark.float().to(device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float().to(device)
                dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(device)

                # encoder - decoder
                if args.use_amp:
                    with torch.cuda.amp.autocast():
                        if args.output_attention:
                            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if args.features == 'MS' else 0
                        outputs = outputs[:, -args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -args.pred_len:, f_dim:].to(device)
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())
                else:
                    if args.output_attention:
                        outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                    f_dim = -1 if args.features == 'MS' else 0
                    outputs = outputs[:, -args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -args.pred_len:, f_dim:]
                    loss = criterion(outputs, batch_y)
                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

                if args.lradj == 'TST':
                    adjust_learning_rate(None, model_optim, scheduler, epoch + 1, args, printout=False)
                    scheduler.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss, vali_mae_loss = vali(args, model, vali_data, vali_loader, criterion, mae_metric,device=device)
            test_loss, test_mae_loss,total_pred_series,total_true_series = vali(args, model, test_data, test_loader, criterion, mae_metric,device=device,return_series=True)
            print(
                "Epoch: {0} | Train Loss: {1:.7f} Vali Loss: {2:.7f} Test Loss: {3:.7f} MAE Loss: {4:.7f}".format(
                    epoch + 1, train_loss, vali_loss, test_loss, test_mae_loss))

            early_stopping(vali_loss, model, args, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if args.lradj != 'TST':
                if args.lradj == 'COS':
                    scheduler.step()
                    print("lr = {:.10f}".format(model_optim.param_groups[0]['lr']))
                else:
                    if epoch == 0:
                        args.learning_rate = model_optim.param_groups[0]['lr']
                        print("lr = {:.10f}".format(model_optim.param_groups[0]['lr']))
                    adjust_learning_rate(None, model_optim, scheduler, epoch + 1, args, printout=True)

            else:
                print('Updating learning rate to {}'.format(scheduler.get_last_lr()[0]))

    if args.save_series:
        np.savez_compressed(os.path.join(path,f'{args.model}_lr{args.lradj}_pred_result.npz'), y_pred=total_pred_series, y_true=total_true_series)
    logging.info(f'exp {args.model_comment}:{setting}, finished! ')
    result_string = f'exp {args.model_comment}:{setting}, epochs: {epoch + 1}, MSE:{test_loss}, MAE:{test_mae_loss} \n'
    logging.info(result_string)
    with open(f'./result/result_{setting}.txt', 'a', encoding='utf-8') as file:
        file.write(f"f'mse:{test_loss},mae:{test_mae_loss}")

if __name__ == '__main__':

    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # setting record of experiments
    setting = (
        f"{args.task_name}_{args.model_id}_model{args.model}"
        f"{args.features}_{args.seq_len}_{args.label_len}_{args.pred_len}_dm{args.d_model}_nh{args.n_heads}_el{args.e_layers}_"
        f"dl{args.d_layers}_df{args.d_ff}_{args.factor}_{args.embed}_lr{args.lradj}_{args.seed}"
    )

    logging.basicConfig(
        level=logging.INFO,
        filename=f'./logs/log_{args.model_comment}',
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    result_save_file = f'./result/result_{setting}.txt'
    if not os.path.exists(result_save_file):
        try:
            run(args,setting)
        except Exception as e:
            logging.error("An error occurred: %s", e)
            logging.error(setting)
            logging.error(traceback.format_exc())
    else:
        print(f'{result_save_file} already exitsed!')