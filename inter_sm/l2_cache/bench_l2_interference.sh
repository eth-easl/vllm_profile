#!/bin/bash

CONFIG=l2_config.json

THREAD_BLOCKS_A=64
THREAD_BLOCKS_B=68

OUTPUT_DIR=output
mkdir -p ${OUTPUT_DIR}

# for loop from 524288 to 8388608 in steps of 524288
# for loop from 2MB to 32MB in steps of 2MB
for NUM_FLOATS in $(seq 524288 524288 8388608); do
    echo "Running colocate_benchmarks.py with NUM_FLOATS=${NUM_FLOATS}"
    python3 colocate_benchmarks.py \
        --config_a ${CONFIG} \
        --config_b ${CONFIG} \
        --tb_a ${THREAD_BLOCKS_A} \
        --tb_b ${THREAD_BLOCKS_B} \
        --num_floats_a ${NUM_FLOATS} \
        --num_floats_b ${NUM_FLOATS} \
        --num_runs 10 > ${OUTPUT_DIR}/nf_${NUM_FLOATS}.txt
done