#!/bin/bash

export TMPDIR=/pub/scratch/elpaul/tmp
mkdir -p $TMPDIR

CONFIG=/pub/scratch/elpaul/vllm_profile/inter_sm/l2_cache/l2_kernel_config.json

TB_A=64
TB_B=68

OUTPUT_DIR=output/l2_hit_rate
mkdir -p ${OUTPUT_DIR}

# NCU profile
for NUM_FLOATS in $(seq 524288 524288 8388608); do
    echo "Running ncu_profile.py with NUM_FLOATS=${NUM_FLOATS}"

    OUTPUT_FILE="${OUTPUT_DIR}/nf_${NUM_FLOATS}"
        # --set full \
    ncu \
        --metrics lts__t_sector_hit_rate.pct,lts__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,lrc__lts2lrc_sectors_op_read.sum \
        -f -o ${OUTPUT_FILE}.ncu-rep \
        python3 colocate_benchmarks.py \
            --config_a ${CONFIG} \
            --config_b ${CONFIG} \
            --tb_a ${TB_A} \
            --tb_b ${TB_B} \
            --num_floats_a ${NUM_FLOATS} \
            --num_floats_b ${NUM_FLOATS} \
            --num_runs 1 \
            --run_alone

    ncu --import "${OUTPUT_FILE}.ncu-rep" --csv > "${OUTPUT_FILE}.csv"
done

# for loop from 524288 to 8388608 in steps of 524288
# for loop from 2MB to 32MB in steps of 2MB
# for NUM_FLOATS in $(seq 524288 524288 8388608); do
#     echo "Running colocate_benchmarks.py with NUM_FLOATS=${NUM_FLOATS}"
#     python3 /pub/scratch/elpaul/vllm_profile/inter_sm/other/colocate_benchmarks.py \
#         --config_a ${CONFIG} \
#         --config_b ${CONFIG} \
#         --tb_a ${TB_A} \
#         --tb_b ${TB_B} \
#         --num_floats_a ${NUM_FLOATS} \
#         --num_floats_b ${NUM_FLOATS} \
#         --num_runs 10 > ${OUTPUT_DIR}/nf_${NUM_FLOATS}.txt
# done