#!/bin/bash

MODEL=llama
# MODEL_CONFIG_FILE=/scratch/elpaul/vllm_profile/.cache/huggingface/hub/models--google--gemma-3-1b-it/snapshots/dcc83ea841ab6100d6b47a070329e1ba4cf78752/config.json
MODEL_CONFIG_FILE=/scratch/elpaul/vllm_profile/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b/config.json
SLEEP_CONFIG=/scratch/elpaul/vllm_profile/intra_sm/tb_scheduler/sleep_config.json

PROFILE_TYPE=decode
NUM_TOKENS=2
NUM_WARMUPS=5
BATCH_SIZE=1
PROMPT_SIZE=1000
NUM_ITERATIONS=10

OUTPUT_FOLDER=output/${MODEL}/bs_${BATCH_SIZE}_ps_${PROMPT_SIZE}/${NUM_TOKENS}_tokens
mkdir -p $OUTPUT_FOLDER

# make sure that we run full model, set num_hidden_layers to 32
jq --argjson name 32 '.num_hidden_layers = $name' "$MODEL_CONFIG_FILE" > tmp.json
mv tmp.json "$MODEL_CONFIG_FILE"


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

# parser latencies
python3 ../process_full_decode_results.py \
    --input_dir "$OUTPUT_FOLDER" \
    --offset "$NUM_TOKENS" \
    --warmup_steps "$NUM_WARMUPS" \
    --tb_scheduler
