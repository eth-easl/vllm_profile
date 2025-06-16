#!/bin/bash

NSYS_FILE="output_comp_mps_50_nobarriers"
INTER_FILE="inter_sm/comp_kernel_config.json"

# echo "------------------------------------"
# echo "Starting MPS"
# export CUDA_VISIBLE_DEVICES=0
# export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps # Select a location that’s accessible to the given $UID
# export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-log # Select a location that’s accessible to the given $UID
# nvidia-cuda-mps-control -d

# function cleanup() {
#     echo "Shutting down MPS control daemon..."
#     echo quit | nvidia-cuda-mps-control
#     echo "MPS control daemon shut down."
# }

# nsys profile \
#     -w true \
#     --trace cuda \
#     --trace-fork-before-exec=true \
#     --cuda-graph-trace node \
#     --force-overwrite true \
#     -o "$NSYS_FILE".nsys-rep \
python3 inter_sm/mps_test_softmax.py \
    --interference_config_json $INTER_FILE \
    --inter_tb 132