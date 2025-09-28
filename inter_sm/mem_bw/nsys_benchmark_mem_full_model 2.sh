#!/bin/bash

MODEL=llama
NUM_TOKENS=10
PROFILE_TYPE=decode
MODEL_CONFIG_FILE=/scratch/fstrati/models/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659/config.json
INTER_FILE="inter_sm/mem_bw/copy_kernel_config.json"
NUM_REQUESTS=5

jq --argjson name 32 '.num_hidden_layers = $name' "$MODEL_CONFIG_FILE" > tmp.json
mv tmp.json "$MODEL_CONFIG_FILE"

for BATCH_SIZE in 8; do
    for PROMPT_SIZE in 16384; do
        RESULTS="inter_sm/mem_bw/results/bs${BATCH_SIZE}/ps${PROMPT_SIZE}/full_model"
        mkdir -p $RESULTS

        for TB in 0 34 68 102 136; do
            echo "$TB"

            OUTPUT_FILE="$RESULTS/output_mem_$TB"

            nsys profile \
                -w true \
                --trace cuda \
                --trace-fork-before-exec=true \
                --cuda-graph-trace node \
                --force-overwrite true \
                -o "$OUTPUT_FILE".nsys-rep \
            python3 inter_sm/gcontext_test.py \
                --model llama \
                --profile $PROFILE_TYPE \
                --prompt_size $PROMPT_SIZE \
                --num_tokens $NUM_TOKENS \
                --batch_size $BATCH_SIZE \
                --num_requests $NUM_REQUESTS \
                --interference_config_json $INTER_FILE \
                --inter_tb $TB \
                --inter_decode > "$OUTPUT_FILE".txt
        done

        python inter_sm/mem_bw/plot_mem_tpot_latency.py --output_dir $RESULTS --fig_path "$RESULTS"/tpot.png --num_tokens $NUM_TOKENS
    done
    # BS_RESULTS="inter_sm/mem_bw/results/bs${BATCH_SIZE}"
    # mkdir $BS_RESULTS
    # python inter_sm/mem_bw/plot_mem_tpot_psizes.py --output_dir $BS_RESULTS --fig_path "$BS_RESULTS"/tpot.png --num_tokens $NUM_TOKENS

done