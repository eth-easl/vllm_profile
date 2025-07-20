import re
import pandas as pd
import os
import sys
import glob
import numpy as np
import matplotlib.pyplot as plt
import argparse

fontsize = 14

metrics=[]#["Memory Throughput", "DRAM Bandwidth"]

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
        ncu_filename = f"output_inter_tb{var}.csv"
        ncu_path=os.path.join(ncu_dir, ncu_filename)
        if os.path.exists(ncu_path):
            metrics_df = read_ncu(ncu_path)
            if "Memory Throughput" not in metrics_df:
                new_metrics = ["gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"]
                ncu_data = [float(metrics_df[m].tolist()[0]) for m in new_metrics]
            else:
                ncu_data = [float(metrics_df[m].tolist()[0]) for m in metrics]
            ncu_metrics.append(ncu_data)
        else:
            ncu_metrics.append([0 for _ in metrics])

        value = get_token_time(input_file, prefill_offset, num_excluded_steps)
        vals.append(value)
        x_input.append(var)
    return x_input, vals, ncu_metrics


def plot_data(all_data, x_input, fig_path, ncu_data=None):
    fig, ax = plt.subplots(figsize=(15, 5))
    metric_ax = ax.twinx()

    for prompt, (x_input, data) in all_data.items():
        ax.plot(x_input, data, label=f"Prompt Size {prompt}", linewidth=3, marker='o')
    ax.set_xlabel("Number of Thread blocks in Interfering kernel", fontsize=fontsize)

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

    args = parser.parse_args()

    prefill_offset = args.num_tokens + 1
    num_excluded_steps = args.num_tokens-1

    ncu_path = f"inter_sm/mem_bw/results/inter_ncu_profiles"
    prompt_data = {}
    for prompt in [1024, 2048, 4096, 8192, 16384]:
        output_dir_prompt = f"{args.output_dir}_ps{prompt}/full_model"
        x_input, data, ncu_data = get_data(output_dir_prompt, prefill_offset, num_excluded_steps, ncu_path)
        prompt_data[prompt] = [x_input, data]
    plot_data(prompt_data, x_input, args.fig_path, ncu_data)