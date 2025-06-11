import re
import pandas as pd
import os
import sys
import glob
import numpy as np
import matplotlib.pyplot as plt

fontsize = 14
mem_tb_nums = [0, 33, 66, 99, 132]

def get_token_time(filename, offset):
    values = []
    with open(filename, 'r') as f:
        for line in f:
            if 'Step' in line:
                print(line)
                tokens = line.split(" ")
                step = int(tokens[1])
                value = float(tokens[-2])
                if step % offset != 0:
                     values.append(value)

    print(values)
    values = values[3:]
    return np.average(values)

def get_data_mem(directory):
    vals = []
    for tb_num in mem_tb_nums:
        input_file = os.path.join(directory, f"output_mem_{tb_num}")
        value = get_token_time(input_file, 11)
        vals.append(value)
    return vals

def plot_data_mem(data):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(mem_tb_nums, data, marker='o')
    ax.set_xlabel("Number of Thread blocks in Interfering kernel", fontsize=fontsize)
    ax.set_ylabel("TPOT (ms)", fontsize=fontsize)
    ax.set_xticks(mem_tb_nums)

    plt.yticks(fontsize=fontsize)
    plt.xticks(fontsize=fontsize)

    plt.savefig("inter_sm/results_mem/mem_tb_nums.png")

if __name__=="__main__":
    data = get_data_mem("inter_sm/results_mem")
    plot_data_mem(data)