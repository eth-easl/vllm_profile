#!/bin/bash
export TMPDIR=/pub/scratch/fstrati/tmp
mkdir -p $TMPDIR

INTER_FILE=inter_sm/mem_bw/copy_kernel_config.json

OUTPUT_FOLDER="inter_sm/mem_bw/results/inter_ncu_profiles_l2_poll"
mkdir -p $OUTPUT_FOLDER

for TB in 34 68 102 136; do
    echo $TB
    NCU_FILE="$OUTPUT_FOLDER/output_inter_tb$TB"
    ncu --target-processes all \
        --set full \
        -f -o $NCU_FILE \
        python3 inter_sm/run_inter_kernel.py \
        --interference_config_json $INTER_FILE \
        --inter_tb $TB \
        --inter_num_floats 4194304

    ncu --import "$NCU_FILE".ncu-rep --csv > "$NCU_FILE".csv
done