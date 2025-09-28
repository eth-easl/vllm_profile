#!/bin/bash

export CUDA_VISIBLE_DEVICES=3
export TEMPDIR=/scratch/elpaul/tmp-nsight-compute-lock # for nsight-compute lock
mkdir -p $TEMPDIR

MODEL=gemma-1b
MODEL_CONFIG_FILE=/scratch/elpaul/vllm_profile/.cache/huggingface/hub/models--google--gemma-3-1b-it/snapshots/dcc83ea841ab6100d6b47a070329e1ba4cf78752/config.json
PROFILE_TYPE=decode
NUM_TOKENS=2
NUM_WARMUPS=2

# ensure we only profile a single hidden layer
jq --argjson name 1 '.num_hidden_layers = $name' "$MODEL_CONFIG_FILE" > tmp.json
mv tmp.json "$MODEL_CONFIG_FILE"

for BATCH_SIZE in 8; do
    for PROMPT_SIZE in 1000; do
        OUTPUT_FOLDER=output/"$MODEL"/bs_"$BATCH_SIZE"_ps_"$PROMPT_SIZE"/single_layer
        mkdir -p "$OUTPUT_FOLDER"

        NCU_PROFILE="$OUTPUT_FOLDER/ncu_metrics"

            # --metrics l1tex__data_pipe_lsu_wavefronts_mem_shared.sum.pct_of_peak_sustained_elapsed \

        ncu --target-processes all \
            --profile-from-start off \
            --replay-mode application \
            --set full \
            -f -o "$NCU_PROFILE".ncu-rep \
            python3 ../../main.py \
                --model $MODEL \
                --profile $PROFILE_TYPE \
                --prompt_size $PROMPT_SIZE \
                --num_tokens $NUM_TOKENS \
                --batch_size $BATCH_SIZE

        # convert to csv output
        # ncu --import "$NCU_PROFILE".ncu-rep --csv > "$NCU_PROFILE".csv
        # rm -f "$NCU_PROFILE".ncu-rep
    done
done