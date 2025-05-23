import argparse
import math
import os
import pandas as pd
import matplotlib.pyplot as plt


def process_ncu(df):
    kernels = []
    metrics_to_get = [
        "lts__t_sector_hit_rate.pct [%]",
        ## mem,
        "l1tex__t_sector_hit_rate.pct [%]",
        "sm__inst_issued.avg.per_cycle_active [inst/cycle]",
        "sm__throughput.avg.pct_of_peak_sustained_elapsed [%]",
        "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed [%]",
        ## pipeline
    ]

    limits = [
        "launch__occupancy_limit_blocks [block]",
        "launch__occupancy_limit_registers [block]",
        "launch__occupancy_limit_shared_mem [block]",
        "launch__occupancy_limit_warps [block]",
    ]

    labels = [
        "Kernel_Name",
        "Duration(us)",
        "Grid_size",
        "Block_size",
        "Max_Blocks_per_SM",
        "SMs_needed",
        "L2_hit_rate",
        "L1_hit_rate",
        "IPC",
        "SM_throughput",
        "GPU_DRAM_throughput",
    ]

    for col_name in df.columns:
        if "gpu__time_duration.avg" in col_name:
            duration_name = col_name
            break

    for index, row in df.iterrows():
        kernel = row["Function Name"]

        print(kernel, row["launch__grid_size"], row["launch__block_size"])

        grid_size = int(row["launch__grid_size"])
        block_size = int(row["launch__block_size"])
        duration = float(row[duration_name])

        blocks_sm = [int(row[limit]) for limit in limits]
        blocks_sm_limit = min(blocks_sm)

        sm_needed = math.ceil(grid_size / blocks_sm_limit)

        kernel_info = [
            kernel,
            duration,
            grid_size,
            block_size,
            blocks_sm_limit,
            sm_needed,
        ]

        for metric in metrics_to_get:
            data = row[metric]
            kernel_info.append(data)

        print(kernel, kernel_info)
        kernels.append(kernel_info)

    df_new = pd.DataFrame(kernels, columns=labels)
    return df_new


def read_nsys(df):
    kernels = []
    for _, row in df.iterrows():
        if ("CUDA memset" not in row["Name"]) and (
            "CUDA memcpy" not in row["Name"]
        ):
            kernels.append(
                [row["Name"], row["Start (ns)"], row["Duration (ns)"]]
            )
    return kernels


def plot_metric(ax1, trace, metric):
    new_times = []
    new_values = []
    for point in trace:
        new_times.append(point[0])
        new_times.append(point[0])
        new_times.append(point[1])

        new_values += [0, point[2], point[2]]

    print(new_times, new_values)

    ax1.step(new_times, new_values)
    ax1.set_ylabel(f"{metric}", fontsize=16)


def get_trace_df(nsys_data, ncu_data, metric):
    trace_start = nsys_data[0][1]
    trace = []

    for it, row in ncu_data.iterrows():
        start = nsys_data[it][1] - trace_start
        duration = nsys_data[it][2]
        value = row[metric]
        trace.append([start, start + duration, value])

    return trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_folder",
        type=str,
        required=True,
        help="folder containg NCU csv and NSY csv trace file",
    )
    args = parser.parse_args()

    # read in ncu and nsys files
    ncu_df, nsys_df = None, None
    for f in os.listdir(args.input_folder):
        if f.endswith("_ncu.csv"):
            ncu_df = pd.read_csv(
                os.path.join(args.input_folder, f), index_col=0
            )
        if f.endswith("gpu_trace.csv"):
            nsys_df = pd.read_csv(os.path.join(args.input_folder, f))

    assert ncu_df is not None
    assert nsys_df is not None

    processed_ncu_df = process_ncu(ncu_df)

    nsys_data = read_nsys(nsys_df)
    valid_metrics = list(processed_ncu_df.columns)[
        2:
    ]  # ignore kernel name + ncu duration

    metrics = [
        "SMs_needed",
        "L2_hit_rate",
        # "L1_hit_rate",
        "IPC",
        # "SM_throughput",
        "GPU_DRAM_throughput",
    ]
    fig, axes = plt.subplots(len(metrics), 1, figsize=(10, 12))

    for idx, metric in enumerate(metrics):
        trace = get_trace_df(nsys_data, processed_ncu_df, metric)
        plot_metric(axes[idx], trace, metric)

    plt.tight_layout()
    plt.savefig(os.path.join(args.input_folder, "metrics.png"), dpi=1000)
