#!/bin/bash

export CUDA_VISIBLE_DEVICES=3

MODEL=gemma-1b
MODEL_CONFIG_FILE=/scratch/elpaul/vllm_profile/.cache/huggingface/hub/models--google--gemma-3-1b-it/snapshots/dcc83ea841ab6100d6b47a070329e1ba4cf78752/config.json

NUM_TOKENS=10
NUM_WARMUPS=2
PROFILE_TYPE=full
INTERFERENCE_CONFIG=/scratch/elpaul/vllm_profile/intra_sm/shared_mem/shared_mem_copy_kernel_config.json

# make sure that we run full model, set num_hidden_layers to 26
jq --argjson name 26 '.num_hidden_layers = $name' "$MODEL_CONFIG_FILE" > tmp.json
mv tmp.json "$MODEL_CONFIG_FILE"

for BATCH_SIZE in 1; do
    for PROMPT_SIZE in 1000; do
        OUTPUT_FOLDER=output/"$MODEL"/bs_"$BATCH_SIZE"_ps_"$PROMPT_SIZE"/full_decode
        mkdir -p $OUTPUT_FOLDER

        for stride in 1 8 16 32; do
            # set interference kernel in config for compute interference
            jq --argjson name "$stride" '.run_args.stride = $name' "$INTERFERENCE_CONFIG" > tmp.json
            mv tmp.json "$INTERFERENCE_CONFIG"
            rm -f tmp.json

            OUTPUT_FILE="${OUTPUT_FOLDER}/stride_${stride}"

            # if compute_inter_kernel is iso, we do not need to set the interference config
            if [ "$comp_inter_kernel" == "0" ]; then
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
                        > "$OUTPUT_FILE".txt
            else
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
            fi
        done

        # plot result
        # python3 ../process_full_decode_results.py --input_dir "$OUTPUT_FOLDER" --shared_mem
    done
done