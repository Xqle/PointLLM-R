#!/bin/bash

PROMPT_INDEX=1  # 0 or 1 for classification, 2 for captioning
ANNO_FILE=omniobject3d_brief_description_val_GT.json

if [ "$PROMPT_INDEX" -eq 2 ]; then
    TASK_TYPE=captioning
else
    TASK_TYPE=classification
fi

MODEL_NAME=QileXu/PointLLM-R-7B
OUTPUT_FILE=PointLLM-R-7B_OmniObject3D_${TASK_TYPE}_prompt${PROMPT_INDEX}.json
OUTPUT_FILE_PATH=./eval/omniobject3d/${TASK_TYPE}/result/${OUTPUT_FILE}

CUDA_VISIBLE_DEVICES=3 python ./pointllm/eval/eval_omniobject3d.py \
    --model_name ${MODEL_NAME} \
    --data_path ./data/omniobject3d_data/dataset/sampled_pc    \
    --output_file_path ${OUTPUT_FILE_PATH}  \
    --pointnum 16384 \
    --batch_size 6 \
    --task_type ${TASK_TYPE} \
    --prompt_index ${PROMPT_INDEX}  \
    --anno_path ./data/anno_data/${ANNO_FILE} \
    --start_eval    \
    --parallel True     \
    --num_workers 20 \
    --gpt_type gemini-3-flash-preview						
							
