#!/bin/bash

PROMPT_SIZE=$1
NUM_TOKENS=$2
BATCH_SIZE=$3

# example to profile decode with Nsys. To profile prefill, change to --profile prefill

nsys profile -w true --trace cuda --capture-range=cudaProfilerApi \
--trace-fork-before-exec=true --cuda-graph-trace node --force-overwrite true \
-o output.nsys-rep python main.py --profile decode --prompt_size $PROMPT_SIZE \
--num_tokens $NUM_TOKENS --batch_size $BATCH_SIZE
