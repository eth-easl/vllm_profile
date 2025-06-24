#!/bin/bash

INPUT_FOLDER=output/gemma-1b/bs_1_ps_1000/single_layer

python3 plot_ipc.py --input_folder $INPUT_FOLDER
python3 plot_ipc.py --input_folder $INPUT_FOLDER --log
python3 plot_ipc.py --input_folder $INPUT_FOLDER --bar
python3 plot_ipc.py --input_folder $INPUT_FOLDER --bar --log
python3 plot_ipc.py --input_folder $INPUT_FOLDER --rel_slowdown