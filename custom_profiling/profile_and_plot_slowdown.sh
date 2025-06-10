#!/bin/bash

export CUDA_VISIBLE_DEVICES=3
export TEMPDIR=/scratch/elpaul/tmp-nsight-compute-lock # for nsight-compute lock
mkdir -p $TEMPDIR

GPU=rtx3090
NUM_TOKENS=2
PROFILE_TYPE=decode
INTERFERENCE_CONFIG=/scratch/elpaul/vllm_profile/vllm/interference/compute_config.json
# INTERFERENCE_CONFIG=/scratch/elpaul/vllm_profile/vllm/interference/sleep_config.json
# INTERFERENCE_CONFIG=/scratch/elpaul/vllm_profile/vllm/interference/copy_config.json

for MODEL in qwen llama gemma-1b; do
    for BATCH_SIZE in 1 4; do
        for PROMPT_SIZE in 100 1000; do

            # run NCU profile which is independent of interference kernel
            OUTPUT_DIR=output/"$GPU"/"$MODEL"/bs_"$BATCH_SIZE"/ps_"$PROMPT_SIZE"
            mkdir -p $OUTPUT_DIR

            NCU_PROFILE="$OUTPUT_DIR"/metrics
            ncu --target-processes all \
                    --profile-from-start off \
                    --replay-mode application \
                    --metrics lts__t_sector_hit_rate.pct,l1tex__t_sector_hit_rate.pct,sm__inst_issued.avg.per_cycle_active,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed \
                    -f -o "$NCU_PROFILE" \
                    python3 ../main.py \
                        --model $MODEL \
                        --profile $PROFILE_TYPE \
                        --prompt_size $PROMPT_SIZE \
                        --num_tokens $NUM_TOKENS \
                        --batch_size $BATCH_SIZE
                
            # convert to csv output
            ncu --import "$NCU_PROFILE".ncu-rep --csv > "$NCU_PROFILE".csv
            rm -f "$NCU_PROFILE".ncu-rep

            for INTERFERENCE_KERNEL in fma_fp32_ilp1 fma_fp32_ilp2 fma_fp32_ilp3 fma_fp32_ilp4; do
            # for INTERFERENCE_KERNEL in nanosleep; do
                echo "############# Running profiling for model: $MODEL, batch size: $BATCH_SIZE, prompt size: $PROMPT_SIZE, interference kernel: $INTERFERENCE_KERNEL #############"

                # create output directory
                INTERF_DIR="$OUTPUT_DIR"/"$INTERFERENCE_KERNEL"
                mkdir -p $INTERF_DIR

                # set interference kernel in config for compute interference
                jq --arg name "$INTERFERENCE_KERNEL" '.run_args.kernel_name = $name' "$INTERFERENCE_CONFIG" > tmp.json
                mv tmp.json "$INTERFERENCE_CONFIG"
                rm -f tmp.json

                NSYS_ISO="$INTERF_DIR"/iso
                NSYS_COL="$INTERF_DIR"/col

                # collect cuda trace in isolation
                nsys profile \
                    -w true \
                    --trace cuda \
                    --capture-range=cudaProfilerApi \
                    --trace-fork-before-exec=true \
                    --cuda-graph-trace node \
                    --force-overwrite true \
                    -o "$NSYS_ISO".nsys-rep \
                        python3 ../main.py \
                            --model $MODEL \
                            --profile $PROFILE_TYPE \
                            --prompt_size $PROMPT_SIZE \
                            --num_tokens $NUM_TOKENS \
                            --batch_size $BATCH_SIZE
                
                # collect cuda trace in colocation
                nsys profile \
                    -w true \
                    --trace cuda \
                    --capture-range=cudaProfilerApi \
                    --trace-fork-before-exec=true \
                    --cuda-graph-trace node \
                    --force-overwrite true \
                    -o "$NSYS_COL".nsys-rep \
                        python3 ../main.py \
                            --model $MODEL \
                            --profile $PROFILE_TYPE \
                            --prompt_size $PROMPT_SIZE \
                            --num_tokens $NUM_TOKENS \
                            --batch_size $BATCH_SIZE \
                            --interference_config_json $INTERFERENCE_CONFIG \
                            --inter_decode
                
                # export cuda trace into sqlite files
                nsys stats \
                    --report cuda_gpu_trace \
                    --force-overwrite true \
                    --force-export true \
                    "$NSYS_ISO".nsys-rep
                
                nsys stats \
                    --report cuda_gpu_trace \
                    --force-overwrite true \
                    --force-export true \
                    "$NSYS_COL".nsys-rep

                # plot metrics
                for METRIC in waves_per_sm ipc l1_hit_rate l2_hit_rate; do
                    PLOT_NAME="$INTERF_DIR"/"$METRIC"
                    python3 plot_kernel_slowdown.py \
                        --isolation_trace "$NSYS_ISO".sqlite \
                        --colocation_trace "$NSYS_COL".sqlite \
                        --plot_name $PLOT_NAME \
                        --metric $METRIC \
                        --gpu $GPU \
                        --ncu_profile "$NCU_PROFILE".csv
                done
            done
        done
    done
done