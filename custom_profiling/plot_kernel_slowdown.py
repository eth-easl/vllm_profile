import argparse
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd

kernels_to_exclude = [
    "CUDA memset",
    "CUDA memcpy",
    "fma_fp32_ilp4",
    "copy_kernel"
]

def read_nsys(df):
    kernels = []
    for _, row in df.iterrows():
        if all([k not in row["Name"] for k in kernels_to_exclude]):
            kernels.append([
                row['Name'],
                row['Start (ns)']/1e6,
                row['Duration (ns)']/1e6 # convert to ms
            ])
    return kernels

def plot_slowdown(iso_kernels: list, coloc_kernels: list, output_dir: str):
    kernel_names = []
    rel_slowdown = []
    abs_slowdown = []
    
    for idx, (name, start, duration) in enumerate(iso_kernels):
        kernel_names.append(name[:25])
        rel_slowdown.append(coloc_kernels[idx][2] / duration)
        abs_slowdown.append(coloc_kernels[idx][2] - duration)

    # reverse lists to have prefill at top and decode at bottom of y-axis
    kernel_names.reverse()
    rel_slowdown.reverse()
    abs_slowdown.reverse()

    y_axis = np.arange(len(kernel_names))

    plt.rcParams.update({"font.size": 18})
    fig, abs_ax = plt.subplots(figsize=(10,15))
    
    abs_ax.barh(y_axis, abs_slowdown, label="Absolute Slowdown", color="C0")
    abs_handles, abs_labels = abs_ax.get_legend_handles_labels()

    rel_ax = abs_ax.twiny()
    rel_ax.plot(rel_slowdown, y_axis, label="Relative Slowdown", color="C3", marker="o")
    rel_handles, rel_labels = rel_ax.get_legend_handles_labels()

    abs_ax.set_yticks(y_axis, kernel_names)
    abs_ax.set_xlabel("Absolute Slowdown [ms]")
    rel_ax.set_xlabel("Relative Slowdown")

    handles = abs_handles + rel_handles
    labels = abs_labels + rel_labels

    plt.legend(handles, labels)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "slowdown.png"))
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--isolation_trace", type=str, required=True, help="Nsys trace when running in isolation")
    parser.add_argument("--colocation_trace", type=str, required=True, help="Nsys trace when running under colocation")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for the plot")
    args = parser.parse_args()
    
    iso_df = pd.read_csv(args.isolation_trace)
    coloc_df = pd.read_csv(args.colocation_trace)
        
    iso_kernels = read_nsys(iso_df)
    coloc_kernels = read_nsys(coloc_df)

    assert len(iso_kernels) == len(coloc_kernels), f"Different number of kernels: {len(iso_kernels)} vs {len(coloc_kernels)}"

    plot_slowdown(iso_kernels, coloc_kernels, args.output_dir)