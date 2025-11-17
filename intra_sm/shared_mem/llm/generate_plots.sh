#!/bin/bash

for BATCH_SIZE in 1; do
    for PROMPT_SIZE in 1000; do
        INPUT_FOLDER=output/gemma-1b/bs_"$BATCH_SIZE"_ps_"$PROMPT_SIZE"/single_layer
        python3 plot_shared_mem.py --input_folder $INPUT_FOLDER
        python3 plot_shared_mem.py --input_folder $INPUT_FOLDER
        python3 plot_shared_mem.py --input_folder $INPUT_FOLDER --log
        python3 plot_shared_mem.py --input_folder $INPUT_FOLDER --bar
        python3 plot_shared_mem.py --input_folder $INPUT_FOLDER --bar --log
        python3 plot_shared_mem.py --input_folder $INPUT_FOLDER --rel_slowdown
    done
done
