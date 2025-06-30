#!/bin/bash

MODEL=llama
BATCH_SIZE=16
NUM_TOKENS=10
PROMPT_SIZE=1000
PROFILE_TYPE=decode
MODEL_CONFIG_FILE=/scratch/fstrati/models/hub/models--meta-llama--Llama-3.1-8B/snapshots/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b/config.json

NUM_REQUESTS=10
INTER_FILE="inter_sm/copy_kernel_config.json"
RESULTS="inter_sm/results_mem"
NSYS_FILE="output"
PLOTS="inter_sm/plots"

TB_SIZES=(0 34 68 102 136)

jq --argjson name 32 '.num_hidden_layers = $name' "$MODEL_CONFIG_FILE" > tmp.json
mv tmp.json "$MODEL_CONFIG_FILE"

# nsys profile \
#     -w true \
#     --trace cuda \
#     --trace-fork-before-exec=true \
#     --cuda-graph-trace node \
#     --force-overwrite true \
#     -o "$NSYS_FILE".nsys-rep \

mkdir -p $RESULTS
mkdir -p $PLOTS
for tb in "${TB_SIZES[@]}"
do
    echo "$tb"
    python3 inter_sm/gcontext_test.py \
            --model $MODEL \
            --profile $PROFILE_TYPE \
            --prompt_size $PROMPT_SIZE \
            --num_tokens $NUM_TOKENS \
            --batch_size $BATCH_SIZE \
            --num_requests $NUM_REQUESTS \
            --interference_config_json $INTER_FILE \
            --inter_tb $tb \
            --inter_decode > "$RESULTS/output_mem_$tb.txt"
done
python inter_sm/process_results.py --output_dir $RESULTS --fig_path $PLOTS/mem.png --num_tokens $NUM_TOKENS --vary_grid