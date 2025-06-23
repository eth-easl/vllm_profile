#!/bin/bash

export CUDA_VISIBLE_DEVICES=3

MODEL=gemma-1b
MODEL_CONFIG_FILE=/scratch/elpaul/vllm_profile/.cache/huggingface/hub/models--google--gemma-3-1b-it/snapshots/dcc83ea841ab6100d6b47a070329e1ba4cf78752/config.json

BATCH_SIZE=1
NUM_TOKENS=10
NUM_WARMUPS=5
PROMPT_SIZE=1000
PROFILE_TYPE=full
INTERFERENCE_CONFIG=/scratch/elpaul/vllm_profile/vllm/interference/compute_config.json

OUTPUT_FOLDER=output/"$MODEL"/bs_"$BATCH_SIZE"_ps_"$PROMPT_SIZE"/full_decode
mkdir -p $OUTPUT_FOLDER

# make sure that we run full model, set num_hidden_layers to 26
jq --argjson name 26 '.num_hidden_layers = $name' "$MODEL_CONFIG_FILE" > tmp.json
mv tmp.json "$MODEL_CONFIG_FILE"

for comp_inter_kernel in fma_fp32_ilp1 fma_fp32_ilp2 fma_fp32_ilp3 fma_fp32_ilp4; do
    echo "Running with compute_inter_kernel: $comp_inter_kernel"

    # set interference kernel in config for compute interference
    jq --arg name "$comp_inter_kernel" '.run_args.kernel_name = $name' "$INTERFERENCE_CONFIG" > tmp.json
    mv tmp.json "$INTERFERENCE_CONFIG"
    rm -f tmp.json

    OUTPUT_FILE="${OUTPUT_FOLDER}/${comp_inter_kernel}"

    # Run the benchmark and save the output
    nsys profile \
        -w true \
        --trace cuda \
        --capture-range=cudaProfilerApi \
        --trace-fork-before-exec=true \
        --cuda-graph-trace node \
        --force-overwrite true \
        -o "$OUTPUT_FILE".nsys-rep \
    python3 ../../main.py \
        --model $MODEL \
        --num_warmup $NUM_WARMUPS \
        --profile $PROFILE_TYPE \
        --prompt_size $PROMPT_SIZE \
        --num_tokens $NUM_TOKENS \
        --batch_size $BATCH_SIZE \
        --interference_config_json $INTERFERENCE_CONFIG \
        --inter_decode \
        > "$OUTPUT_FILE".txt
done

# plot result
python3 ../process_full_decode_results.py --input_dir "$OUTPUT_FOLDER" --ipc