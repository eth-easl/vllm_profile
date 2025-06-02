#!/bin/bash

MODEL=llama
BATCH_SIZE=1
NUM_TOKENS=10
PROMPT_SIZE=1000
PROFILE_TYPE=decode
OUTPUT_DIR=output
MPS_PERC=50

# output files
NSYS_ISO_FILE="$OUTPUT_DIR"/"$MODEL"_iso_"$MPS_PERC"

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

# always shut down MPS control daemon
trap "cleanup; exit" SIGINT

# collect cuda trace in isolation
# nsys profile \
#     -w true \
#     --trace cuda \
#     --capture-range=cudaProfilerApi \
#     --trace-fork-before-exec=true \
#     --cuda-graph-trace node \
#     --force-overwrite true \
#     -o "$NSYS_ISO_FILE".nsys-rep \
#         python3 main.py \
#             --model $MODEL \
#             --profile $PROFILE_TYPE \
#             --prompt_size $PROMPT_SIZE \
#             --num_tokens $NUM_TOKENS \
#             --batch_size $BATCH_SIZE \
#             --mps $MPS_PERC
python3 inter_sm/mps_test.py \
            --model $MODEL \
            --profile $PROFILE_TYPE \
            --prompt_size $PROMPT_SIZE \
            --num_tokens $NUM_TOKENS \
            --batch_size $BATCH_SIZE \
            --mps $MPS_PERC \
            --interference_config_json $1