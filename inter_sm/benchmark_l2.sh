#!/bin/bash

MODEL=llama
BATCH_SIZE=16
NUM_TOKENS=10
PROMPT_SIZE=1000
PROFILE_TYPE=decode

NUM_REQUESTS=10
INTER_FILE="inter_sm/l2_kernel_config.json"
RESULTS="inter_sm/results_l2"
NSYS_FILE="output_l2"
TB=68
NUM_FLOATS=(4096 8192 16384 32768 65536 131072 262144 524288 1048576 2097152 4194304 8388608)

# nsys profile \
#     -w true \
#     --trace cuda \
#     --trace-fork-before-exec=true \
#     --cuda-graph-trace node \
#     --force-overwrite true \
#     -o "$NSYS_FILE".nsys-rep \

mkdir -p $RESULTS
for nf in "${NUM_FLOATS[@]}"
do
    echo "$nf"
    python3 inter_sm/gcontext_test.py \
        --model $MODEL \
        --profile $PROFILE_TYPE \
        --prompt_size $PROMPT_SIZE \
        --num_tokens $NUM_TOKENS \
        --batch_size $BATCH_SIZE \
        --num_requests $NUM_REQUESTS \
        --interference_config_json $INTER_FILE \
        --inter_tb $TB \
        --inter_num_floats $nf \
        --inter_decode > "$RESULTS/output_l2_$nf.txt"
done