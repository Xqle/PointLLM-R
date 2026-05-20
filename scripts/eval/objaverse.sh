#!/bin/bash

PROMPT_INDEX=2  # 0 or 1 for classification, 2 for captioning
VAL_NUM=3000 # 200 or 3000
ANNO_FILE=PointLLM_brief_description_val_${VAL_NUM}_GT.json

if [ "$PROMPT_INDEX" -eq 2 ]; then
    TASK_TYPE=captioning
else
    TASK_TYPE=classification
fi

MODEL_NAME=QileXu/PointLLM-R-7B
OUTPUT_FILE=PointLLM-R-7B_${ANNO_FILE%.json}_Objaverse_${TASK_TYPE}_prompt${PROMPT_INDEX}.json
OUTPUT_FILE_PATH=./eval/objaverse/${TASK_TYPE}/result/$VAL_NUM/${OUTPUT_FILE}

CUDA_VISIBLE_DEVICES=$((PROMPT_INDEX+4)) python ./pointllm/eval/eval_objaverse.py \
    --model_name ${MODEL_NAME} \
    --data_path ./data/objaverse_data    \
    --anno_path ./data/anno_data/${ANNO_FILE} \
    --output_file_path ${OUTPUT_FILE_PATH}  \
    --pointnum 8192 \
    --batch_size 12 \
    --task_type ${TASK_TYPE} \
    --prompt_index ${PROMPT_INDEX}  \
    --start_eval    \
    --parallel True     \
    --num_workers 16 \
    --gpt_type gemini-3-flash-preview