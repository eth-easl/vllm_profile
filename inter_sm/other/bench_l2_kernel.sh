#!/bin/bash

CONFIG_A=/pub/scratch/elpaul/vllm_profile/inter_sm/other/l2_high_hit_low_tp.json
CONFIG_B=/pub/scratch/elpaul/vllm_profile/inter_sm/l2_cache/l2_kernel_config.json

TB_A=64
TB_B=68

NUM_FLOATS_A=1310720 # 10 MB

OUTPUT_DIR=output
mkdir -p ${OUTPUT_DIR}

for NUM_FLOATS_B in 1310720 2621440 3932160 5242880 6553660 7864320; do
    echo "Running colocate_benchmarks.py with NUM_FLOATS_B=${NUM_FLOATS_B}"
    python3 /pub/scratch/elpaul/vllm_profile/inter_sm/other/colocate_benchmarks.py \
        --config_a ${CONFIG_A} \
        --config_b ${CONFIG_B} \
        --tb_a ${TB_A} \
        --tb_b ${TB_B} \
        --num_floats_a ${NUM_FLOATS_A} \
        --num_floats_b ${NUM_FLOATS_B} \
        --num_runs 5 > ${OUTPUT_DIR}/colocate_benchmarks_${NUM_FLOATS_B}.txt
done