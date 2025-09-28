import pandas as pd
import argparse
import math

def process_ncu(args):
    df = pd.read_csv(f'{args.ncu_file}', index_col=0)
    kernels = []
    metrics_to_get = [
        'lts__t_sector_hit_rate.pct [%]',
        ## mem,
        'l1tex__t_sector_hit_rate.pct [%]',
        'sm__inst_issued.avg.per_cycle_active [inst/cycle]',
        'sm__throughput.avg.pct_of_peak_sustained_elapsed [%]',
        'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed [%]'
        ## pipeline
    ]

    limits = [
        'launch__occupancy_limit_blocks [block]',
        'launch__occupancy_limit_registers [block]',
        'launch__occupancy_limit_shared_mem [block]',
        'launch__occupancy_limit_warps [block]'
    ]

    labels = [
        'Kernel_Name',
        'Duration(us)',
        'Grid_size',
        'Block_size',
        'Max_Blocks_per_SM',
        'SMs_needed',
        'L2_hit_rate',
        'L1_hit_rate',
        'IPC',
        'SM_throughput',
        'GPU_DRAM_throughput'
    ]

    for col_name in df.columns:
        if 'gpu__time_duration.avg [us]' in col_name:
            duration_name = col_name
            break

    for index, row in df.iterrows():
        kernel = row['Function Name']

        print(kernel, row['launch__grid_size'], row['launch__block_size'])

        grid_size = int(row['launch__grid_size'].replace("'", ""))
        block_size = int(row['launch__block_size'].replace("'", ""))
        duration = float(row[duration_name])

        blocks_sm = [int(row[limit]) for limit in limits]
        blocks_sm_limit = min(blocks_sm)

        sm_needed = math.ceil(grid_size/blocks_sm_limit)

        kernel_info = [kernel, duration, grid_size, block_size, blocks_sm_limit, sm_needed]

        for metric in metrics_to_get:
            data = row[metric]
            kernel_info.append(data)

        print(kernel, kernel_info)
        kernels.append(kernel_info)

    df_new = pd.DataFrame(kernels, columns=labels)
    print(df_new)
    df_new.to_csv(f'{args.output_file}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--ncu_file', type=str, required=True,
                            help='NCU file')
    parser.add_argument('--output_file', type=str, required=True,
                            help='Output file')
    args = parser.parse_args()
    process_ncu(args)
