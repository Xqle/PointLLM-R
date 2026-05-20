master_port=$((RANDOM % (65535 - 60000 + 1) + 60000))
# Get the filename without extension
filename=$(basename "$0" | cut -f 1 -d '.')

dir_path=$(cd "$(dirname "$0")/.." && pwd)

TAG=CoT
date=$(date +%Y%m%d%H%M)
MODEL_NAME=PointLLM_7B_v1.2 

DATA_NUM=55k
CoT_PROMPT_INDEX=2
model_name_or_path=RunsenXu/${MODEL_NAME} # Path to the output dir of stage 1 training
data_path=data/objaverse_data
anno_path=data/anno_data/PoCoTI_55k.json
output_dir=checkpoints/$TAG'_'$date'_'$DATA_NUM'_'${MODEL_NAME}

cd $dir_path

PYTHONPATH=$dir_path:$PYTHONPATH \
torchrun --nnodes=1 --nproc_per_node=8 --master_port=$master_port pointllm/train/train_mem.py \
    --model_name_or_path $model_name_or_path \
    --data_path $data_path \
    --anno_path $anno_path \
    --output_dir $output_dir \
    --version v1 \
    --model_max_length 2048 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --evaluation_strategy "no" \
    --eval_steps 100 \
    --save_strategy "epoch" \
    --save_steps 2400 \
    --save_total_limit 5 \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --bf16 True \
    --fix_llm False \
    --fix_pointnet True \
    --report_to wandb \
    --run_name $filename \
    --gradient_checkpointing True \
    --stage_2 True \
    --fsdp "full_shard auto_wrap" \
    --fsdp_transformer_layer_cls_to_wrap 'LlamaDecoderLayer' \
    --conversation_types "detailed_description" "single_round" "multi_round" \
    --use_color True    \
    --wandb_run_name $date'_'$TAG'_'$DATA_NUM'_'$MODEL_NAME