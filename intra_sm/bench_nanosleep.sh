#!/bin/bash

MODEL=gemma-1b
BATCH_SIZE=1
NUM_TOKENS=10
PROMPT_SIZE=1000
PROFILE_TYPE=full
NUM_WARMUP=5

OUTPUT_FOLDER="output/nanosleep"
mkdir -p "$OUTPUT_FOLDER"

# run llama without interference
OUTPUT_ISO="$OUTPUT_FOLDER/iso"
# nsys profile \
#     -w true \
#     --trace cuda \
#     --capture-range=cudaProfilerApi \
#     --trace-fork-before-exec=true \
#     --cuda-graph-trace node \
#     --force-overwrite true \
#     -o "$OUTPUT_ISO".nsys-rep \
        # python3 ../main.py \
        #     --model $MODEL \
        #     --profile $PROFILE_TYPE \
        #     --prompt_size $PROMPT_SIZE \
        #     --num_tokens $NUM_TOKENS \
        #     --batch_size $BATCH_SIZE \
        #     > "$OUTPUT_ISO.txt"

# run llama colocated with sleep kernel
OUTPUT_COL="$OUTPUT_FOLDER/col"
# nsys profile \
#     -w true \
#     --trace cuda \
#     --capture-range=cudaProfilerApi \
#     --trace-fork-before-exec=true \
#     --cuda-graph-trace node \
#     --force-overwrite true \
#     -o "$OUTPUT_COL".nsys-rep \
#         python3 ../main.py \
#             --model $MODEL \
#             --profile $PROFILE_TYPE \
#             --prompt_size $PROMPT_SIZE \
#             --num_tokens $NUM_TOKENS \
#             --batch_size $BATCH_SIZE \
#             --interference_config_json /scratch/elpaul/vllm_profile/vllm/interference/sleep_config.json \
#             --inter_decode \
#             > "$OUTPUT_COL.txt"

# plot result
python3 process_results.py --input_dir "$OUTPUT_FOLDER" --tb_scheduler