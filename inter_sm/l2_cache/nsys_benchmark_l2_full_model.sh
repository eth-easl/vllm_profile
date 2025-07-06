#!/bin/bash

MODEL=llama
NUM_TOKENS=10
PROFILE_TYPE=decode
MODEL_CONFIG_FILE=/pub/scratch/elpaul/vllm_profile/.cache/huggingface/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659/config.json
INTER_FILE="inter_sm/l2_cache/l2_kernel_config.json"
NUM_REQUESTS=5
NUM_WARMUPS=$(($NUM_REQUESTS-1))
TB=68

jq --argjson name 32 '.num_hidden_layers = $name' "$MODEL_CONFIG_FILE" > tmp.json
mv tmp.json "$MODEL_CONFIG_FILE"

for BATCH_SIZE in 1 8 16; do
    for PROMPT_SIZE in 100 1000; do
        RESULTS="inter_sm/l2_cache/results/bs${BATCH_SIZE}_ps${PROMPT_SIZE}/full_model"
        mkdir -p $RESULTS

        # for nf in 8192 32768 65536 131072 262144 524288 1048576 2097152 4194304 5242880 6291456 7340032 8388608 9437184 10485760; do
        #     echo "$nf"
        #     NSYS_FILE="output_$nf"
        #     if [ "$nf" == "iso" ]; then
        #         nsys profile \
        #             -w true \
        #             --trace cuda \
        #             --trace-fork-before-exec=true \
        #             --cuda-graph-trace node \
        #             --force-overwrite true \
        #             -o "$RESULTS/$NSYS_FILE".nsys-rep \
        #             python3 inter_sm/gcontext_test.py \
        #                 --model $MODEL \
        #                 --profile $PROFILE_TYPE \
        #                 --prompt_size $PROMPT_SIZE \
        #                 --num_tokens $NUM_TOKENS \
        #                 --batch_size $BATCH_SIZE \
        #                 --num_requests $NUM_REQUESTS \
        #                 --num_warmup $NUM_WARMUPS \
        #                 --interference_config_json $INTER_FILE \
        #                 --inter_tb 0 \
        #                 --inter_num_floats 0 \
        #                 --inter_decode > "$RESULTS/output_0.txt"
        #     else
        #         nsys profile \
        #             -w true \
        #             --trace cuda \
        #             --trace-fork-before-exec=true \
        #             --cuda-graph-trace node \
        #             --force-overwrite true \
        #             -o "$RESULTS/$NSYS_FILE".nsys-rep \
        #             python3 inter_sm/gcontext_test.py \
        #                 --model $MODEL \
        #                 --profile $PROFILE_TYPE \
        #                 --prompt_size $PROMPT_SIZE \
        #                 --num_tokens $NUM_TOKENS \
        #                 --batch_size $BATCH_SIZE \
        #                 --num_requests $NUM_REQUESTS \
        #                 --num_warmup $NUM_WARMUPS \
        #                 --interference_config_json $INTER_FILE \
        #                 --inter_tb $TB \
        #                 --inter_num_floats $nf \
        #                 --inter_decode > "$RESULTS/output_l2_$nf.txt"
        #     fi
        # done

        python inter_sm/l2_cache/plot_l2_tpot_latency.py --output_dir $RESULTS --fig_path "$RESULTS"/tpot.png --num_tokens $NUM_TOKENS
    done
done