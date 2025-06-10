#!/bin/bash

MODEL=llama
BATCH_SIZE=16
NUM_TOKENS=10
PROMPT_SIZE=1000
PROFILE_TYPE=decode

MPS_PERC=50
INTER_FILE="inter_sm/comp_kernel_config.json"
RESULTS="inter_sm/results_comp"

NSYS_FILE="output_comp_1_512_3"

echo "------------------------------------"
echo "Starting MPS"
export CUDA_VISIBLE_DEVICES=0
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps # Select a location that’s accessible to the given $UID
export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-log # Select a location that’s accessible to the given $UID
nvidia-cuda-mps-control -d

function cleanup() {
    echo "Shutting down MPS control daemon..."
    echo quit | nvidia-cuda-mps-control
    echo "MPS control daemon shut down."
}

# nsys profile \
#     -w true \
#     --trace cuda \
#     --trace-fork-before-exec=true \
#     --cuda-graph-trace node \
#     --force-overwrite true \
#     -o "$NSYS_FILE".nsys-rep \
CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50 python3 inter_sm/mps_test.py \
            --model $MODEL \
            --profile $PROFILE_TYPE \
            --prompt_size $PROMPT_SIZE \
            --num_tokens $NUM_TOKENS \
            --batch_size $BATCH_SIZE \
            --mps $MPS_PERC \
            --interference_config_json $INTER_FILE \
            --inter_tb 1
