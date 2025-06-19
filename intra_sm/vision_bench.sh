#!/bin/bash

INTERF_CONFIG=/scratch/elpaul/vllm_profile/vllm/interference/compute_config.json

nsys profile \
    -w true \
    --trace cuda \
    --capture-range=cudaProfilerApi \
    --force-overwrite true \
    --output vision.nsys-rep \
        python3 vision.py \
            --interference_config_json $INTERF_CONFIG