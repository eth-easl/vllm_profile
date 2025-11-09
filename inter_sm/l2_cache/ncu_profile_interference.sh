#!/bin/bash

CONFIG=l2_config.json

OUTPUT_DIR=output
mkdir -p ${OUTPUT_DIR}

THREAD_BLOCKS_A=64
THREAD_BLOCKS_B=68

# NCU profile
for NUM_FLOATS in $(seq 524288 524288 8388608); do
    echo "Running ncu_profile.py with NUM_FLOATS=${NUM_FLOATS}"

    OUTPUT_FILE="${OUTPUT_DIR}/nf_${NUM_FLOATS}"
        # --set full \
    ncu \
        --metrics lts__t_sector_hit_rate.pct,lts__throughput.avg.pct_of_peak_sustained_elapsed \
        -f -o ${OUTPUT_FILE}.ncu-rep \
        python3 colocate_benchmarks.py \
            --config_a ${CONFIG} \
            --config_b ${CONFIG} \
            --THREAD_BLOCKS_A ${THREAD_BLOCKS_A} \
            --THREAD_BLOCKS_B ${THREAD_BLOCKS_B} \
            --num_floats_a ${NUM_FLOATS} \
            --num_floats_b ${NUM_FLOATS} \
            --num_runs 1 \
            --run_alone

    ncu --import "${OUTPUT_FILE}.ncu-rep" --csv > "${OUTPUT_FILE}.csv"
done