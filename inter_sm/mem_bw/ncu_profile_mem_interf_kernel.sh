#!/bin/bash

INTER_FILE=mem_bw_config.json

OUTPUT_FOLDER="results/inter_ncu_profiles_l2_poll"
mkdir -p $OUTPUT_FOLDER

# adjust the number of thread blocks based on GPU that you are running on
for TB in 34 68 102 136; do
    echo $TB
    NCU_FILE="$OUTPUT_FOLDER/output_inter_tb$TB"
    ncu --target-processes all \
        --set full \
        -f -o $NCU_FILE \
        python3 run_inter_kernel.py \
        --interference_config_json $INTER_FILE \
        --inter_tb $TB \
        --inter_num_floats 4194304 # TODO check if this is enough

    ncu --import "$NCU_FILE".ncu-rep --csv > "$NCU_FILE".csv
done