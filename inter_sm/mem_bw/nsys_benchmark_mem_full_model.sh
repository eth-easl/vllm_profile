#!/bin/bash

# Model to benchmark, update the model config file path accordingly
MODEL=llama
MODEL_CONFIG_FILE=/home/elpaul/vllm_profile/.cache/huggingface/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659/config.json

# configure number of hidden layers to profile by changing the model's config.json file
NUM_HIDDEN_LAYERS=32
jq --argjson name $NUM_HIDDEN_LAYERS '.num_hidden_layers = $name' $MODEL_CONFIG_FILE > tmp.json
mv tmp.json $MODEL_CONFIG_FILE

# Profile configuration
INTERFERENCE_CONFIG="mem_bw_config.json"
PROFILE_TYPE=decode
NUM_TOKENS=10
NUM_WARMUP=5


for BATCH_SIZE in 8; do
    for PROMPT_SIZE in 16384; do

        # set up output folder
        OUTPUT_FOLDER="output/bs${BATCH_SIZE}/ps${PROMPT_SIZE}/full_model"
        mkdir -p $OUTPUT_FOLDER

        # increase number of thread blocks to increase memory bandwidth utilization
        for TB in 0 34 68 102 136; do
            echo "Running interference kernel with $TB thread blocks"

            OUTPUT_FILE="$OUTPUT_FOLDER/mem_bw_$TB"

            nsys profile \
                -w true \
                --trace cuda \
                --trace-fork-before-exec=true \
                --cuda-graph-trace node \
                --force-overwrite true \
                -o "$OUTPUT_FILE".nsys-rep \
            python3 ../../main.py \
                --model $MODEL \
                --num_warmup $NUM_WARMUP \
                --profile $PROFILE_TYPE \
                --prompt_size $PROMPT_SIZE \
                --num_tokens $NUM_TOKENS \
                --batch_size $BATCH_SIZE \
                --interference_config_json $INTERFERENCE_CONFIG \
                --num_tb $TB \
                --num_threads_per_block 1024 \
                --inter_decode > "$OUTPUT_FILE".txt
        done

        # python plot_mem_tpot_latency.py --output_dir $OUTPUT_FOLDER --fig_path "$OUTPUT_FOLDER"/tpot.png --num_tokens $NUM_TOKENS
    done

done