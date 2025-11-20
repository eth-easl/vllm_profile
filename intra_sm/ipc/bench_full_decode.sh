#!/bin/bash

# Model to benchmark, update the model config file path accordingly
MODEL=gemma-1b
MODEL_CONFIG_FILE=~/vllm_profile/.cache/huggingface/hub/models--google--gemma-3-1b-it/snapshots/dcc83ea841ab6100d6b47a070329e1ba4cf78752/config.json

# configure number of hidden layers to profile by changing the model's config.json file
NUM_HIDDEN_LAYERS=26
jq --argjson name $NUM_HIDDEN_LAYERS '.num_hidden_layers = $name' $MODEL_CONFIG_FILE > tmp.json
mv tmp.json $MODEL_CONFIG_FILE

# Profile configuration
INTERFERENCE_CONFIG=compute_config.json
PROFILE_TYPE=full
NUM_TOKENS=6
NUM_WARMUPS=5


for BATCH_SIZE in 1 4 8; do
    for PROMPT_SIZE in 100 1000; do

        # set up output folder
        OUTPUT_FOLDER=output/"$MODEL"/bs_"$BATCH_SIZE"_ps_"$PROMPT_SIZE"/full_decode
        mkdir -p $OUTPUT_FOLDER

        # increase IPC by choosing interference kernel with increasing ILP degree
        # iso means that we are running vllm in isolation without any interference
        for comp_inter_kernel in iso fma_fp32_ilp1 fma_fp32_ilp2 fma_fp32_ilp3 fma_fp32_ilp4; do
            echo "Running with compute_inter_kernel: $comp_inter_kernel"

            # update the interference config file by setting the correct interference kernel name
            jq --arg name "$comp_inter_kernel" '.run_args.kernel_name = $name' "$INTERFERENCE_CONFIG" > tmp.json
            mv tmp.json "$INTERFERENCE_CONFIG"
            rm -f tmp.json

            OUTPUT_FILE="${OUTPUT_FOLDER}/${comp_inter_kernel}"

            # if compute_inter_kernel is iso, we do not need to set the interference config
            if [ "$comp_inter_kernel" == "iso" ]; then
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
        # python3 ../process_full_decode_results.py \
        #     --input_dir "$OUTPUT_FOLDER" \
        #     --offset "$NUM_TOKENS" \
        #     --warmup_steps "$NUM_WARMUPS" \
        #     --ipc
    done
done