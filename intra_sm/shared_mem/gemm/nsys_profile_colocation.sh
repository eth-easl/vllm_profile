#!/bin/bash

OUTPUT_DIR="output"
mkdir -p $OUTPUT_DIR

for STRIDE in 1 2 4 8 16 32; do
    OUTPUT_FILE=$OUTPUT_DIR/stride_"$STRIDE".nsys-rep

    nsys profile --trace cuda \
        --trace-fork-before-exec=true \
        --cuda-graph-trace node \
        --force-overwrite true \
        -o $OUTPUT_FILE \
        python3 run_gemm.py \
            --stride $STRIDE \
            --num_runs 100
done