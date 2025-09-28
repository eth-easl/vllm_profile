#!/bin/bash

PROMPT_SIZE=$1
NUM_TOKENS=$2
BATCH_SIZE=$3

# example to profile decode with NCU. To profile prefill, change to --profile prefill

ncu --target-processes all --profile-from-start off -f -o output.ncu-rep --set full python main.py \
--profile decode --prompt_size $PROMPT_SIZE --num_tokens $NUM_TOKENS --batch_size $BATCH_SIZE
