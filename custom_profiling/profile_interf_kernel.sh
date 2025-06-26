#!/bin/bash

export TEMPDIR=/scratch/elpaul/tmp-nsight-compute-lock # for nsight-compute lock
mkdir -p $TEMPDIR

OUTPUT_FOLDER=output/interference_kernels
mkdir -p $OUTPUT_FOLDER

INTERFERENCE_CONFIG=/scratch/elpaul/vllm_profile/intra_sm/shared_mem/shared_mem_copy_kernel_config.json

for KERNEL in 1 2 4 8; do
    echo "Profiling interference kernel: $KERNEL"

    # set interference kernel in config for compute interference
    # jq --arg name "$KERNEL" '.run_args.kernel_name = $name' "$INTERFERENCE_CONFIG" > tmp.json
    jq --argjson name "$KERNEL" '.run_args.stride = $name' "$INTERFERENCE_CONFIG" > tmp.json
    mv tmp.json "$INTERFERENCE_CONFIG"
    rm -f tmp.json

    OUTPUT_FILE="${OUTPUT_FOLDER}/shared_mem_${KERNEL}.ncu-rep"

    # Run the benchmark and save the output
    ncu --set full \
        -f -o $OUTPUT_FILE \
        python3 run_interf_kernel.py \
            --kernel_config $INTERFERENCE_CONFIG
done