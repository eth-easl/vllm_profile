#!/bin/bash

MODEL=llama
BATCH_SIZE=16
NUM_TOKENS=2
PROMPT_SIZE=1000
PROFILE_TYPE=decode
NUM_REQUESTS=3
MODEL_CONFIG_FILE=/scratch/fstrati/models/hub/models--meta-llama--Llama-3.1-8B/snapshots/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b/config.json

mkdir -p ncu_profiles
NCU_PROFILE=ncu_profiles/"$MODEL"_bs_"$BATCH_SIZE"_ps_"$PROMPT_SIZE"_single_gcontext
INTER_FILE="inter_sm/copy_kernel_config.json"

jq --argjson name 1 '.num_hidden_layers = $name' "$MODEL_CONFIG_FILE" > tmp.json
mv tmp.json "$MODEL_CONFIG_FILE"

# Note: we need to run with green contexts (but no interference)
# this is why we provide the interference file
ncu --target-processes all \
    --profile-from-start off \
    --set full \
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