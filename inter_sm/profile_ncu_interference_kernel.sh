#!/bin/bash
export TMPDIR=/pub/scratch/elpaul/tmp
mkdir -p $TMPDIR

INTER_FILE="inter_sm/l2_kernel_config.json"
TB=68
# NUM_FLOATS=(5242880 6291456 7340032)
#(65536 131072 262144 524288 1048576 2097152 4194304)
RESULTS="inter_sm/inter_l2_ncu_profiles"

mkdir -p $RESULTS

for nf in 32768 65536 131072 262144 524288 1048576 2097152 4194304 5242880 6291456 7340032 8388608 9437184 10485760
do
    mb=$((4 * nf))
    echo $mb
    NCU_FILE="$RESULTS/output_inter_mb$mb"
    ncu --target-processes all \
        --metrics lts__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct \
        -f -o $NCU_FILE \
        python3 inter_sm/run_inter_kernel.py \
        --interference_config_json $INTER_FILE \
        --inter_tb $TB \
        --inter_num_floats $nf
    ncu --import "$NCU_FILE".ncu-rep --csv > "$NCU_FILE".csv

done