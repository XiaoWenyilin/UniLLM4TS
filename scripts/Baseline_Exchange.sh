train_epochs=20
learning_rate=0.01

batch_size=24
d_model=32 #32
d_ff=128
data_root_path='UniLLM4TS/dataset/'

model=$1 #'Autoformer'
comment=$2 #'Baseline'

python run_baseline.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path $data_root_path \
  --data_path exchange_rate.csv \
  --model_id Exchange_96_96 \
  --model $model \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --factor 3 \
  --enc_in 8 \
  --dec_in 8 \
  --c_out 8 \
  --des 'Exp' \
  --itr 1 \
  --d_model $d_model \
  --d_ff $d_ff \
  --batch_size $batch_size \
  --learning_rate $learning_rate \
  --train_epochs $train_epochs \
  --model_comment $comment

