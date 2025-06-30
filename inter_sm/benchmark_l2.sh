#!/bin/bash

MODEL=llama
BATCH_SIZE=16
NUM_TOKENS=10
PROMPT_SIZE=1000
PROFILE_TYPE=decode
MODEL_CONFIG_FILE=/scratch/fstrati/models/hub/models--meta-llama--Llama-3.1-8B/snapshots/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b/config.json

NUM_REQUESTS=10
INTER_FILE="inter_sm/l2_kernel_config.json"
RESULTS="inter_sm/results_l2"
TB=68
#NUM_FLOATS=(32768 65536 131072 262144 524288 1048576 2097152 4194304 5242880 6291456 7340032 8388608 9437184 10485760)
NUM_FLOATS=(4096 8192 16384)

jq --argjson name 32 '.num_hidden_layers = $name' "$MODEL_CONFIG_FILE" > tmp.json
mv tmp.json "$MODEL_CONFIG_FILE"

mkdir -p $RESULTS
for nf in "${NUM_FLOATS[@]}"
do
    echo "$nf"
    NSYS_FILE="output_$nf"

    nsys profile \
    -w true \
    --trace cuda \
    --trace-fork-before-exec=true \
    --cuda-graph-trace node \
    --force-overwrite true \
    -o "$RESULTS/$NSYS_FILE".nsys-rep \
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