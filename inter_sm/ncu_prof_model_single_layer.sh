#!/bin/bash

export TMPDIR=/pub/scratch/elpaul/tmp
mkdir -p $TMPDIR

MODEL=llama
PROFILE_TYPE=decode
NUM_TOKENS=2
NUM_REQUESTS=3
MODEL_CONFIG_FILE=/pub/scratch/elpaul/vllm_profile/.cache/huggingface/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659/config.json
INTER_FILE="inter_sm/l2_cache/l2_kernel_config.json"

jq --argjson name 1 '.num_hidden_layers = $name' "$MODEL_CONFIG_FILE" > tmp.json
mv tmp.json "$MODEL_CONFIG_FILE"

OUTPUT_FOLDER="inter_sm/ncu_model_profiles/single_layer"
mkdir -p $OUTPUT_FOLDER

# Note: we need to run with green contexts (but no interference)
# this is why we provide the interference file
for BATCH_SIZE in 1 8 16; do
    for PROMPT_SIZE in 100 1000; do
        NCU_PROFILE="${OUTPUT_FOLDER}/bs${BATCH_SIZE}_ps${PROMPT_SIZE}"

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