#!/bin/bash
export TMPDIR=/pub/scratch/elpaul/tmp
mkdir -p $TMPDIR

INTER_FILE=inter_sm/l2_cache/ncu_profile_l2_interf_kernel.sh
TB=68

OUTPUT_FOLDER="inter_sm/ncu_model_prof/interference_kernels"
mkdir -p $OUTPUT_FOLDER

for TB in 0 34 68 102 136; do
    echo $TB
    NCU_FILE="$OUTPUT_FOLDER/output_inter_tb$TB"
    ncu --target-processes all \
        --metrics lts__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct \
        -f -o $NCU_FILE \
        python3 inter_sm/run_inter_kernel.py \
        --interference_config_json $INTER_FILE \
        --inter_tb $TB \
        --inter_num_floats 536870912 # 2 GB

    ncu --import "$NCU_FILE".ncu-rep --csv > "$NCU_FILE".csv
done