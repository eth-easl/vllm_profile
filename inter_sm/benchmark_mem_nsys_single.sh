#!/bin/bash

MODEL=llama
BATCH_SIZE=16
NUM_TOKENS=2
PROMPT_SIZE=1000
PROFILE_TYPE=decode
MODEL_CONFIG_FILE=/scratch/fstrati/models/hub/models--meta-llama--Llama-3.1-8B/snapshots/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b/config.json

NUM_REQUESTS=10
NUM_WARMUPS=$(($NUM_REQUESTS-1))
INTER_FILE="inter_sm/copy_kernel_config.json"
RESULTS="inter_sm/results_mem_single_layer"
PLOTS="inter_sm/plots"

TB_SIZES=(68)

mkdir -p $RESULTS
mkdir -p $PLOTS

jq --argjson name 1 '.num_hidden_layers = $name' "$MODEL_CONFIG_FILE" > tmp.json
mv tmp.json "$MODEL_CONFIG_FILE"

for tb in "${TB_SIZES[@]}"
do
    echo "$tb"
    NSYS_FILE="$RESULTS/mem$tb/output_1_range_$tb"
    mkdir -p "$RESULTS/mem$tb"
    echo "$NSYS_FILE"


    nsys profile \
        -w true \
        --trace cuda \
        --capture-range=cudaProfilerApi \
        --trace-fork-before-exec=true \
        --cuda-graph-trace node \
        --export sqlite \
        --force-overwrite true \
        -o "$NSYS_FILE".nsys-rep \
    python3 inter_sm/gcontext_test.py \
            --model $MODEL \
            --profile $PROFILE_TYPE \
            --prompt_size $PROMPT_SIZE \
            --num_tokens $NUM_TOKENS \
            --batch_size $BATCH_SIZE \
            --num_requests $NUM_REQUESTS \
            --num_warmup $NUM_WARMUPS \
            --interference_config_json $INTER_FILE \
            --inter_tb $tb \
            --inter_decode > "$RESULTS/mem$tb/output_mem_$tb.txt"
done
#python3 inter_sm/extract_lats.py --input_folder $RESULTS
