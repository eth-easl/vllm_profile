#!/bin/bash

MODEL=qwen
BATCH_SIZE=1
NUM_TOKENS=2
PROMPT_SIZE=1000
PROFILE_TYPE=decode
INTERFERENCE_CONFIG=/scratch/elpaul/vllm_profile/vllm/interference/compute_config.json
OUTPUT_DIR=output

mkdir -p $OUTPUT_DIR

# output files
NSYS_ISO_FILE="$OUTPUT_DIR"/"$MODEL"_iso
NSYS_COL_FILE="$OUTPUT_DIR"/"$MODEL"_col

# collect cuda trace in isolation
nsys profile \
    -w true \
    --trace cuda \
    --capture-range=cudaProfilerApi \
    --trace-fork-before-exec=true \
    --cuda-graph-trace node \
    --force-overwrite true \
    -o "$NSYS_ISO_FILE".nsys-rep \
        python3 ../main.py \
            --model $MODEL \
            --profile $PROFILE_TYPE \
            --prompt_size $PROMPT_SIZE \
            --num_tokens $NUM_TOKENS \
            --batch_size $BATCH_SIZE

# collect cuda trace in colocation
nsys profile \
    -w true \
    --trace cuda \
    --capture-range=cudaProfilerApi \
    --trace-fork-before-exec=true \
    --cuda-graph-trace node \
    --force-overwrite true \
    -o "$NSYS_COL_FILE".nsys-rep \
        python3 ../main.py \
            --model $MODEL \
            --profile $PROFILE_TYPE \
            --prompt_size $PROMPT_SIZE \
            --num_tokens $NUM_TOKENS \
            --batch_size $BATCH_SIZE \
            --interference_config_json $INTERFERENCE_CONFIG \
            --inter_decode

# convert cuda trace to csv files
nsys stats \
    --report cuda_gpu_trace \
    --force-overwrite true \
    --format csv,column \
    --output .,- \
    "$NSYS_ISO_FILE".nsys-rep

nsys stats \
    --report cuda_gpu_trace \
    --force-overwrite true \
    --format csv,column \
    --output .,- \
    "$NSYS_COL_FILE".nsys-rep

# plot the slowdown
ISO_CSV_FILE="$NSYS_ISO_FILE"_cuda_gpu_trace.csv
COL_CSV_FILE="$NSYS_COL_FILE"_cuda_gpu_trace.csv

python3 plot_kernel_slowdown.py \
    --isolation_trace $ISO_CSV_FILE \
    --colocation_trace $COL_CSV_FILE \
    --output_dir $OUTPUT_DIR