#!/bin/bash

MODEL=llama
NUM_TOKENS=2
PROFILE_TYPE=decode
MODEL_CONFIG_FILE=/pub/scratch/elpaul/vllm_profile/.cache/huggingface/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659/config.json
INTER_FILE="inter_sm/l2_cache/l2_kernel_config.json"

NUM_REQUESTS=3
NUM_WARMUPS=$(($NUM_REQUESTS-1))
NUM_ITRS=5

jq --argjson name 1 '.num_hidden_layers = $name' "$MODEL_CONFIG_FILE" > tmp.json
mv tmp.json "$MODEL_CONFIG_FILE"

for BATCH_SIZE in 1 8 16; do
    for PROMPT_SIZE in 100 1000; do
        RESULTS="inter_sm/l2_cache/results/bs${BATCH_SIZE}_ps${PROMPT_SIZE}/single_layer"
        mkdir -p $RESULTS

        # for nf in iso 16384 1048576 4194304 6291456;
        for nf in 524288;
        do
            echo "$nf"
            OUTPUT_FOLDER=$RESULTS/l2_$nf
            mkdir -p $OUTPUT_FOLDER

            for i in $(seq 1 $NUM_ITRS)
            do
                echo "Running iteration $i of $NUM_ITRS"
                OUTPUT_FILE="${OUTPUT_FOLDER}/run_${i}"

                        # --capture-range=cudaProfilerApi \
                if [ "$nf" == "iso" ]; then
                    nsys profile \
                        -w true \
                        --trace cuda \
                        --trace-fork-before-exec=true \
                        --cuda-graph-trace node \
                        --export sqlite \
                        --force-overwrite true \
                        -o "$OUTPUT_FILE".nsys-rep \
                    python3 inter_sm/gcontext_test.py \
                            --model $MODEL \
                            --profile $PROFILE_TYPE \
                            --prompt_size $PROMPT_SIZE \
                            --num_tokens $NUM_TOKENS \
                            --batch_size $BATCH_SIZE \
                            --num_requests $NUM_REQUESTS \
                            --num_warmup $NUM_WARMUPS \
                            --interference_config_json $INTER_FILE \
                            --inter_tb 0 \
                            --inter_num_floats 0 > "$OUTPUT_FILE".txt
                else
                        # --capture-range=cudaProfilerApi \
                    echo "Running with interference config nf=$nf"
                    nsys profile \
                        -w true \
                        --trace cuda \
                        --trace-fork-before-exec=true \
                        --cuda-graph-trace node \
                        --export sqlite \
                        --force-overwrite true \
                        -o "$OUTPUT_FILE".nsys-rep \
                    python3 inter_sm/gcontext_test.py \
                            --model $MODEL \
                            --profile $PROFILE_TYPE \
                            --prompt_size $PROMPT_SIZE \
                            --num_tokens $NUM_TOKENS \
                            --batch_size $BATCH_SIZE \
                            --num_requests $NUM_REQUESTS \
                            --num_warmup $NUM_WARMUPS \
                            --interference_config_json $INTER_FILE \
                            --inter_tb 68 \
                            --inter_num_floats $nf \
                            --inter_decode > "$OUTPUT_FILE".txt
                fi
            done

            python3 inter_sm/extract_single_layer_lats.py \
                --input_folder $OUTPUT_FOLDER \
                --batch_size $BATCH_SIZE \
                --prompt_size $PROMPT_SIZE \
                --num_tokens $NUM_TOKENS \
                --decode
        done
    done
done
