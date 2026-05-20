#!/bin/bash

PROMPT_INDEX=0  # 0 or 1

MODEL_NAME=QileXu/PointLLM-R-7B
OUTPUT_FILE=PointLLM-R-7B_ModelNet_classification_prompt${PROMPT_INDEX}.json
OUTPUT_FILE_PATH=./eval/modelnet40/result/${OUTPUT_FILE}


CUDA_VISIBLE_DEVICES=$(($PROMPT_INDEX+4)) python ./pointllm/eval/eval_modelnet_cls.py \
    --model_name ${MODEL_NAME} \
    --split test \
    --output_file_path ${OUTPUT_FILE_PATH}  \
    --prompt_index ${PROMPT_INDEX}  \
    --batch_size 8 \
    --start_eval \
    --parallel True \
    --num_workers 16 \
    --gpt_type qwen-flash