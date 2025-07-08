#!/bin/bash

TB=68
INTER_FILE="inter_sm/l2_kernel_config.json"


NUM_FLOATS=(4096 8192 16384 32768 65536 131072 262144 524288 1048576 2097152 4194304 8388608)
for nf in "${NUM_FLOATS[@]}"
do
    echo "$nf"
    ncu --target-processes all --set full -f -o output_$nf.ncu-rep \
    python3 inter_sm/run_inter_kernel.py \
    --interference_config_json $INTER_FILE \
    --inter_tb $TB \
    --inter_num_floats $nf

done