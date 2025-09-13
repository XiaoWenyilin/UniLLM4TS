model_name=UniTSLLM
train_epochs=20
learning_rate=0.01
llama_layers=32

batch_size=24
d_model=32
d_ff=128
data_root_path='UniLLM4TS/dataset/'
llm_model_path='/root/'


llm_model_name=$1 #'GPT2'
llm_dim=$2 #768
alignment_type=$3
llm_parameters_type=$4
using_prompt=$5 #0
output_hidden_cut=$6 #1
without_llm_model=$7 #1
reset_llm_parameters=$8 #1
comment=$9 #''
seed=${10}

accelerate launch --multi_gpu --mixed_precision bf16 --num_processes $num_process run_unitsllm.py \
CUDA_VISIBLE_DEVICES=0,1 python run_unitsllm.py \
  --task_name long_term_forecast \
  --train_or_test 'train' \
  --root_path $data_root_path \
  --data_path exchange_rate.csv \
  --model_id Exchange_96_96 \
  --model $model_name \
  --without_llm_model $without_llm_model \
  --llm_model_path $llm_model_path \
  --llm_model $llm_model_name \
  --llm_dim $llm_dim \
  --alignment_type $alignment_type \
  --llm_parameters_type $llm_parameters_type \
  --using_prompt $using_prompt \
  --output_hidden_cut $output_hidden_cut \
  --reset_llm_parameters $reset_llm_parameters \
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
  --llm_layers $llama_layers \
  --train_epochs $train_epochs \
  --max_padding_lenth 256 \
  --model_comment $comment \
  --seed $seed
