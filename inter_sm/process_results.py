import re
import pandas as pd
import os
import sys
import glob
import numpy as np
import matplotlib.pyplot as plt
import argparse

fontsize = 14

def get_token_time(filename, prefill_offset, num_excluded_steps):
    values = []
    with open(filename, 'r') as f:
        for line in f:
            if 'Step' in line:
                print(line)
                tokens = line.split(" ")
                step = int(tokens[1])
                value = float(tokens[-2])
                if step % prefill_offset != 0:
                     values.append(value)

    values = values[num_excluded_steps:] # exclude first request
    print(values)

    return np.average(values)

def get_data(directory, prefill_offset, num_excluded_steps):
    vals = []
    x_input = []
    x_input_files = []

    # make sure files are sorted
    for filename in os.listdir(directory):
        if "txt" in filename:
            var=int(filename.split("_")[-1].split(".")[0])
            x_input_files.append([var, filename])
    x_input_files.sort()

    for var, filename in x_input_files:
        input_file = os.path.join(directory, filename)
        print(filename)
        value = get_token_time(input_file, prefill_offset, num_excluded_steps)
        vals.append(value)
        x_input.append(var)
    return x_input, vals


def plot_data(data, x_input, fig_path, vary_grid=False, vary_floats=False):
    fig, ax = plt.subplots(figsize=(15, 5))

    if vary_grid:
        ax.plot(x_input, data, marker='o')
        ax.set_xlabel("Number of Thread blocks in Interfering kernel", fontsize=fontsize)
    elif vary_floats:
        x_input = [round(x*4/(1024*1024),3) if x%(1024*1024)!=0 else (x*4)//(1024*1024) for x in x_input]
        ax.plot(x_input, data, marker='o')
        ax.set_xscale('log', base=2)
        ax.set_xlabel("Input array size in Interfering kernel (MB)", fontsize=fontsize)

    ax.set_ylabel("TPOT (ms)", fontsize=fontsize)
    ax.set_xticks(x_input, x_input)

    plt.yticks(fontsize=fontsize)
    plt.xticks(fontsize=fontsize)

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

    x_input, data = get_data(args.output_dir, prefill_offset, num_excluded_steps)
    plot_data(data, x_input, args.fig_path, args.vary_grid, args.vary_floats)