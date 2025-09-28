import argparse
import os
import numpy as np
import matplotlib.pyplot as plt

fontsize = 14

def get_token_time(filename, offset, warmup_steps):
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
    values = values[warmup_steps:]
    return np.percentile(values, 95)

def get_data_mem(directory, configs, offset, warmup_steps):
    vals = []
    for conf in configs:
        input_file = os.path.join(directory, f"{conf}.txt")
        value = get_token_time(input_file, offset, warmup_steps)
        vals.append(value)
        print(f"Directory: {directory}, Configuration: {conf}, TPOT [ms]: {value:.2f}")
    return vals

def plot_data_mem(data, output_dir: str, configs):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(configs, data)
    ax.set_xlabel("Configuration", fontsize=fontsize)
    ax.set_ylabel("TPOT [ms]", fontsize=fontsize)
    ax.set_xticks(configs)

    plt.yticks(fontsize=fontsize)
    plt.xticks(fontsize=fontsize)

    plt.savefig(os.path.join(output_dir, "plot.png"))

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="output/gemma-1b", help="Directory containing the result files")
    parser.add_argument("--offset", type=int, default=10, help="Offset for the token time extraction")
    parser.add_argument("--warmup_steps", type=int, default=3, help="Number of warmup steps to ignore in the token time extraction")
    parser.add_argument("--tb_scheduler", action="store_true", help="TB scheduler interference")
    parser.add_argument("--ipc", action="store_true", help="IPC interference")
    parser.add_argument("--shared_mem", action="store_true", help="Shared memory interference")
    args = parser.parse_args()
    
    if args.tb_scheduler:
        configs = ["iso", "col"]
    elif args.ipc:
        configs = ["iso", "fma_fp32_ilp1", "fma_fp32_ilp2", "fma_fp32_ilp3", "fma_fp32_ilp4"]
    elif args.shared_mem:
        configs = ["stride_0", "stride_1", "stride_2", "stride_4", "stride_8"]
    else:
        raise ValueError("Please specify either --tb_scheduler or --ipc")

    data = get_data_mem(args.input_dir, configs, args.offset+1, args.warmup_steps)
    plot_data_mem(data, args.input_dir, configs)