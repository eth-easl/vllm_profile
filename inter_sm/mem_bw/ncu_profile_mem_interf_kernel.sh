#!/bin/bash
export TMPDIR=/pub/scratch/elpaul/tmp
mkdir -p $TMPDIR

INTER_FILE=inter_sm/mem_bw/copy_kernel_config.json

OUTPUT_FOLDER="inter_sm/mem_bw/results/inter_ncu_profiles"
mkdir -p $OUTPUT_FOLDER

for TB in 34 68 102 136; do
    echo $TB
    NCU_FILE="$OUTPUT_FOLDER/output_inter_tb$TB"
    ncu --target-processes all \
        --metrics gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed \
        -f -o $NCU_FILE \
        python3 inter_sm/run_inter_kernel.py \
        --interference_config_json $INTER_FILE \
        --inter_tb $TB \
        --inter_num_floats 1073741824 # 1 GB

    ncu --import "$NCU_FILE".ncu-rep --csv > "$NCU_FILE".csv
done