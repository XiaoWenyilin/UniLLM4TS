model_name=UniTSLLM
train_epochs=30
learning_rate=0.02
llama_layers=32
batch_size=24
d_model=32
d_ff=128
llm_model_path='/data/coding'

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

master_port=00097
num_process=4
#cd /data/coding/UniLLM4TS

accelerate launch --multi_gpu --mixed_precision bf16 --num_processes $num_process --main_process_port $master_port run_unitsllm.py \
  --task_name long_term_forecast \
  --root_path /data/coding/UniLLM4TS/dataset \
  --data_path nasdaq.csv \
  --model_id nasdaq_36_24 \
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
  --seq_len 36 \
  --label_len 24 \
  --pred_len 24 \
  --factor 3 \
  --enc_in 5 \
  --dec_in 5 \
  --c_out 5 \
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