#!/bin/bash

MODEL=llama
BATCH_SIZE=16
NUM_TOKENS=10
PROMPT_SIZE=1000
PROFILE_TYPE=decode

NUM_REQUESTS=10
INTER_FILE="inter_sm/comp_kernel_config.json"
RESULTS="inter_sm/results_comp"
NSYS_FILE="output"
PLOTS="inter_sm/plots"

TB_SIZES=(0 34 68 102 136)

# nsys profile \
#     -w true \
#     --trace cuda \
#     --trace-fork-before-exec=true \
#     --cuda-graph-trace node \
#     --force-overwrite true \
#     -o "$NSYS_FILE".nsys-rep \

mkdir -p $RESULTS
mkdir -p $PLOTS

# for tb in "${TB_SIZES[@]}"
# do
#     echo "$tb"
#     python3 inter_sm/gcontext_test.py \
#             --model $MODEL \
#             --profile $PROFILE_TYPE \
#             --prompt_size $PROMPT_SIZE \
#             --num_tokens $NUM_TOKENS \
#             --batch_size $BATCH_SIZE \
#             --num_requests $NUM_REQUESTS \
#             --interference_config_json $INTER_FILE \
#             --inter_tb $tb \
#             --inter_decode > "$RESULTS/output_comp_$tb.txt"
# done

python inter_sm/process_results.py --output_dir $RESULTS --fig_path $PLOTS/comp.png --num_tokens $NUM_TOKENS --vary_grid