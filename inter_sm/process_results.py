import re
import pandas as pd
import os
import sys
import glob
import numpy as np
import matplotlib.pyplot as plt

fontsize = 14
mem_tb_nums = [0, 34, 68, 102, 136]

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

def get_data_mem(directory, prefill_offset, num_excluded_steps):
    vals = []
    for tb_num in mem_tb_nums:
        input_file = os.path.join(directory, f"output_mem_{tb_num}")
        value = get_token_time(input_file, prefill_offset, num_excluded_steps)
        vals.append(value)
    return vals

def plot_data_mem(data, fig_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(mem_tb_nums, data, marker='o')
    ax.set_xlabel("Number of Thread blocks in Interfering kernel", fontsize=fontsize)
    ax.set_ylabel("TPOT (ms)", fontsize=fontsize)
    ax.set_xticks(mem_tb_nums)

    plt.yticks(fontsize=fontsize)
    plt.xticks(fontsize=fontsize)

    plt.savefig(fig_path)

if __name__=="__main__":
    output_dir = sys.argv[1]
    fig_path = sys.argv[2]
    num_tokens = int(sys.argv[3])

    prefill_offset = num_tokens + 1
    num_excluded_steps = num_tokens-1

    data = get_data_mem(sys.argv[1], prefill_offset, num_excluded_steps)
    plot_data_mem(data, fig_path)