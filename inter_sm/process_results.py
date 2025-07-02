import re
import pandas as pd
import os
import sys
import glob
import numpy as np
import matplotlib.pyplot as plt
import argparse

fontsize = 14

metrics=["L2 Cache Throughput", "L2 Hit Rate"]

def read_ncu(ncu_profile: str) -> pd.DataFrame:
    # FIXME
    df = pd.read_csv(ncu_profile)
    metrics_df = df.pivot_table(
        index=["ID", "Kernel Name"],
        columns="Metric Name",
        values="Metric Value",
        aggfunc="first"
    ).reset_index().drop(columns=["ID"])
    return metrics_df

def get_token_time(filename, prefill_offset, num_excluded_steps):
    values = []
    with open(filename, 'r') as f:
        for line in f:
            if 'Step' in line:
                tokens = line.split(" ")
                step = int(tokens[1])
                value = float(tokens[-2])
                if step % prefill_offset != 0:
                     values.append(value)

    values = values[num_excluded_steps:] # exclude first request

    return np.average(values)

def get_data(directory, prefill_offset, num_excluded_steps, ncu_dir=None):
    vals = []
    x_input = []
    x_input_files = []
    ncu_metrics = []

    # make sure files are sorted
    for filename in os.listdir(directory):
        if "txt" in filename:
            var=int(filename.split("_")[-1].split(".")[0])
            x_input_files.append([var, filename])
    x_input_files.sort()

    for var, filename in x_input_files:
        input_file = os.path.join(directory, filename)
        ncu_filename = f"output_inter_mb{var*4}.csv"
        ncu_path=os.path.join(ncu_dir, ncu_filename)
        print(input_file, ncu_path)
        if os.path.exists(ncu_path):
            metrics_df = read_ncu(ncu_path)
            if "L2 Cache Throughput" not in metrics_df:
                new_metrics = ["lts__throughput.avg.pct_of_peak_sustained_elapsed","lts__t_sector_hit_rate.pct"]
                ncu_data = [float(metrics_df[m].tolist()[0]) for m in new_metrics]
            else:
                ncu_data = [float(metrics_df[m].tolist()[0]) for m in metrics]
            ncu_metrics.append(ncu_data)
        else:
            ncu_metrics.append([0 for _ in metrics])

        print(ncu_metrics)

        value = get_token_time(input_file, prefill_offset, num_excluded_steps)
        vals.append(value)
        x_input.append(var)
    return x_input, vals, ncu_metrics


def plot_data(data, x_input, fig_path, ncu_data=None, vary_grid=False, vary_floats=False):
    fig, ax = plt.subplots(figsize=(15, 5))
    metric_ax = ax.twinx()

    if vary_grid:
        ax.plot(x_input, data, marker='o')
        ax.set_xlabel("Number of Thread blocks in Interfering kernel", fontsize=fontsize)
    elif vary_floats:
        x_input = [round(x*4/(1024*1024),3) if x%(1024*1024)!=0 else (x*4)//(1024*1024) for x in x_input]
        ax.plot(x_input, data, marker='o', color='black', label="TPOT")
        ax.set_xscale('log', base=2)
        ax.set_xlabel("Input array size in Interfering kernel (MB)", fontsize=fontsize)

    metrics_list = {}
    for i,metric in enumerate(metrics):
        ncu_data_i = [x[i] for x in ncu_data]
        metric_ax.plot(x_input, ncu_data_i, label=metric, linewidth=2, linestyle="--", marker="*", markersize=5)

    ax.set_ylabel("TPOT (ms)", fontsize=fontsize)
    ax.set_xticks(x_input, x_input, fontsize=fontsize)
    ax.tick_params(axis='both', which='major', labelsize=fontsize)

    plt.yticks(fontsize=fontsize)
    #plt.xticks(fontsize=fontsize)

    lat_handles, lat_labels = ax.get_legend_handles_labels()
    met_handles, met_labels = metric_ax.get_legend_handles_labels()
    handles = lat_handles + met_handles
    labels = lat_labels + met_labels
    plt.legend(handles, labels, loc="center left", fontsize=fontsize)

    plt.savefig(fig_path)

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, help="Results dir")
    parser.add_argument("--fig_path", type=str, help="Path to save plot")
    parser.add_argument("--num_tokens", type=int, help="Number of output tokens")
    parser.add_argument("--vary_grid", default=False, action='store_true', help="Vary grid size")
    parser.add_argument("--vary_floats", default=False, action='store_true', help="Vary number of input/output floats")

    args = parser.parse_args()

    prefill_offset = args.num_tokens + 1
    num_excluded_steps = args.num_tokens-1

    ncu_path = f"inter_sm/inter_l2_ncu_profiles"
    x_input, data, ncu_data = get_data(args.output_dir, prefill_offset, num_excluded_steps, ncu_path)
    plot_data(data, x_input, args.fig_path, ncu_data, args.vary_grid, args.vary_floats)