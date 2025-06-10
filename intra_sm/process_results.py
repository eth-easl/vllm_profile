import argparse
import os
import numpy as np
import matplotlib.pyplot as plt

fontsize = 14
interf_kernels = ["fma_fp32_ilp1", "fma_fp32_ilp2", "fma_fp32_ilp3", "fma_fp32_ilp4"]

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
    for ik in interf_kernels:
        input_file = os.path.join(directory, f"{ik}.txt")
        value = get_token_time(input_file, 6)
        vals.append(value)
    return vals

def plot_data_mem(data, output_dir: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(interf_kernels, data)
    ax.set_xlabel("Interference Kernel", fontsize=fontsize)
    ax.set_ylabel("TPOT (ms)", fontsize=fontsize)
    ax.set_xticks(interf_kernels)

    plt.yticks(fontsize=fontsize)
    plt.xticks(fontsize=fontsize)

    plt.savefig(os.path.join(output_dir, "ipc.png"))

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="output/gemma-1b", help="Directory containing the result files")
    args = parser.parse_args()
    data = get_data_mem(args.input_dir)
    plot_data_mem(data, args.input_dir)