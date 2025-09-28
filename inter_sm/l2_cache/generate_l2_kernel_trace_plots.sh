#!/bin/bash

for BATCH_SIZE in 1 8 16; do
    for PROMPT_SIZE in 100 1000; do
        INPUT_FOLDER="inter_sm/l2_cache/results/bs${BATCH_SIZE}_ps${PROMPT_SIZE}/single_layer"
        NCU_PROFILE="inter_sm/ncu_model_profiles/single_layer/bs${BATCH_SIZE}_ps${PROMPT_SIZE}.csv"

        python3 inter_sm/l2_cache/plot_l2_kernel_trace.py --input_folder $INPUT_FOLDER --ncu_profile $NCU_PROFILE --log --bar
        python3 inter_sm/l2_cache/plot_l2_kernel_trace.py --input_folder $INPUT_FOLDER --ncu_profile $NCU_PROFILE --rel_slowdown --bar
    done
done