#!/bin/bash

export TMPDIR=/pub/scratch/elpaul/tmp
mkdir -p $TMPDIR

MODEL=llama
PROFILE_TYPE=decode
NUM_TOKENS=2
NUM_REQUESTS=3
MODEL_CONFIG_FILE=/pub/scratch/elpaul/vllm_profile/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b/config.json
INTER_FILE="inter_sm/l2_kernel_config.json"

jq --argjson name 1 '.num_hidden_layers = $name' "$MODEL_CONFIG_FILE" > tmp.json
mv tmp.json "$MODEL_CONFIG_FILE"

# Note: we need to run with green contexts (but no interference)
# this is why we provide the interference file
for BATCH_SIZE in 1 8 16; do
    for PROMPT_SIZE in 100 1000; do
        RESULTS="inter_sm/results_l2_bs${BATCH_SIZE}_ps${PROMPT_SIZE}/single_layer"
        mkdir -p $RESULTS

        NCU_PROFILE="${RESULTS}/ncu_metrics"

            # --set full \
        ncu --target-processes all \
            --profile-from-start off \
            --replay-mode application \
            --metrics lts__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct \
            -f -o "$NCU_PROFILE".ncu-rep \
        python3 inter_sm/gcontext_test.py \
            --model $MODEL \
            --profile $PROFILE_TYPE \
            --prompt_size $PROMPT_SIZE \
            --num_tokens $NUM_TOKENS \
            --batch_size $BATCH_SIZE \
            --num_requests $NUM_REQUESTS \
            --interference_config_json $INTER_FILE \
            --inter_tb 0

        # convert to csv output
        ncu --import "$NCU_PROFILE".ncu-rep --csv > "$NCU_PROFILE".csv
    done
done