#!/bin/bash

# Model to benchmark, update the model config file path accordingly
MODEL=llama
MODEL_CONFIG_FILE=~/vllm_profile/.cache/huggingface/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659/config.json

# configure number of hidden layers to profile by changing the model's config.json file
NUM_HIDDEN_LAYERS=32
jq --argjson name $NUM_HIDDEN_LAYERS '.num_hidden_layers = $name' $MODEL_CONFIG_FILE > tmp.json
mv tmp.json $MODEL_CONFIG_FILE

# Profile settings
SLEEP_CONFIG=sleep_config.json
PROFILE_TYPE=decode
NUM_TOKENS=2
NUM_WARMUPS=5

BATCH_SIZE=1
PROMPT_SIZE=1000

OUTPUT_FOLDER=output/${MODEL}/bs_${BATCH_SIZE}_ps_${PROMPT_SIZE}/${NUM_TOKENS}_tokens
mkdir -p $OUTPUT_FOLDER

# run model in isolation
ISO_FILE="${OUTPUT_FOLDER}"/iso
nsys profile \
    -w true \
    --trace cuda \
    --capture-range=cudaProfilerApi \
    --trace-fork-before-exec=true \
    --cuda-graph-trace node \
    --export sqlite \
    --force-overwrite true \
    -o "$ISO_FILE".nsys-rep \
    python3 ../../main.py \
        --model $MODEL \
        --num_warmup $NUM_WARMUPS \
        --prompt_size $PROMPT_SIZE \
        --profile $PROFILE_TYPE \
        --num_tokens $NUM_TOKENS \
        --batch_size $BATCH_SIZE > "$ISO_FILE".txt

# colocate model with sleep kernel
COL_FILE="${OUTPUT_FOLDER}/col"
nsys profile \
    -w true \
    --trace cuda \
    --capture-range=cudaProfilerApi \
    --trace-fork-before-exec=true \
    --cuda-graph-trace node \
    --export sqlite \
    --force-overwrite true \
    -o "$COL_FILE".nsys-rep \
    python3 ../../main.py \
        --model $MODEL \
        --num_warmup $NUM_WARMUPS \
        --profile $PROFILE_TYPE \
        --prompt_size $PROMPT_SIZE \
        --num_tokens $NUM_TOKENS \
        --batch_size $BATCH_SIZE \
        --interference_config_json $SLEEP_CONFIG \
        --inter_decode > "$COL_FILE".txt

# parse latencies
python3 ../process_full_decode_results.py \
    --input_dir "$OUTPUT_FOLDER" \
    --offset "$NUM_TOKENS" \
    --warmup_steps "$NUM_WARMUPS" \
    --tb_scheduler
