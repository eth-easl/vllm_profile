#!/bin/bash

# Model to benchmark. Update the model config file path accordingly
MODEL=gemma-1b
MODEL_CONFIG_FILE=~/vllm_profile/.cache/huggingface/hub/models--google--gemma-3-1b-it/snapshots/dcc83ea841ab6100d6b47a070329e1ba4cf78752/config.json

INTERFERENCE_CONFIG=shared_mem_copy_kernel_config.json
PROFILE_TYPE=decode
NUM_TOKENS=2
NUM_WARMUPS=2
NUM_ITRS=5

# make sure that we only profile a single hidden layer, set num_hidden_layers to 1
jq --argjson name 1 '.num_hidden_layers = $name' "$MODEL_CONFIG_FILE" > tmp.json
mv tmp.json "$MODEL_CONFIG_FILE"

for BATCH_SIZE in 1; do
    for PROMPT_SIZE in 1000; do
        for stride in 0 1 8 16 32; do
            echo "Running with stride: $stride"

            # update the interference config file by setting the correct interference kernel name
            jq --argjson name "$stride" '.run_args.stride = $name' "$INTERFERENCE_CONFIG" > tmp.json
            mv tmp.json "$INTERFERENCE_CONFIG"
            rm -f tmp.json

            # set up output folder
            OUTPUT_FOLDER=output/"$MODEL"/bs_"$BATCH_SIZE"_ps_"$PROMPT_SIZE"/single_layer/stride_"$stride"
            mkdir -p $OUTPUT_FOLDER

            for i in $(seq 1 $NUM_ITRS); do
                echo "Running iteration $i of $NUM_ITRS"

                OUTPUT_FILE="${OUTPUT_FOLDER}/run_${i}"

                # if the strides is 0, we don't run any interference kernel and don't set the interference config
                if [ "$stride" == "0" ]; then
                    nsys profile \
                        -w true \
                        --trace cuda \
                        --capture-range=cudaProfilerApi \
                        --trace-fork-before-exec=true \
                        --cuda-graph-trace node \
                        --export sqlite \
                        --force-overwrite true \
                        -o "$OUTPUT_FILE".nsys-rep \
                        python3 ../../main.py \
                            --model $MODEL \
                            --num_warmup $NUM_WARMUPS \
                            --profile $PROFILE_TYPE \
                            --prompt_size $PROMPT_SIZE \
                            --num_tokens $NUM_TOKENS \
                            --batch_size $BATCH_SIZE
                else
                    nsys profile \
                        -w true \
                        --trace cuda \
                        --capture-range=cudaProfilerApi \
                        --trace-fork-before-exec=true \
                        --cuda-graph-trace node \
                        --export sqlite \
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
                            --inter_decode
                fi
            done

            # process output and gather all latencies into single file
            python3 ../extract_lats.py --input_folder $OUTPUT_FOLDER
        done
    done
done