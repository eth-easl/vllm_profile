import argparse
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd

from utils import *

kernels_to_exclude = [
    "CUDA memset",
    "CUDA memcpy",
]

interference_kernels = [
    "mul_fp32_ilp4",
    "fma_fp32_ilp1",
    "fma_fp32_ilp2",
    "fma_fp32_ilp3",
    "fma_fp32_ilp4",
    "interf_copy_kernel",
    "sleep_kernel",
]

metrics = {
    'l2_hit_rate': 'lts__t_sector_hit_rate.pct',
    'l1_hit_rate': 'l1tex__t_sector_hit_rate.pct',
    'ipc': 'sm__inst_issued.avg.per_cycle_active',
    'sm_throughput': 'sm__throughput.avg.pct_of_peak_sustained_elapsed',
    'dram_throughput': 'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed',
    'waves_per_sm': 'launch__waves_per_multiprocessor',
}

def hbar_abs_latency(ax, y_axis: list, iso_df: pd.DataFrame, coloc_df: pd.DataFrame):
    upper_y_axis = np.array(y_axis) + 0.2
    lower_y_axis = np.array(y_axis) - 0.2
    ax.barh(upper_y_axis, iso_df[DURATION], height=0.4, label="Isolation Lat", color="C0")
    ax.barh(lower_y_axis, coloc_df[DURATION], height=0.4, label="Colocation Lat", color="C1")
    ax.set_xlabel("Latency (ms)")


def hbar_rel_slowdown(ax, y_axis: list, iso_df: pd.DataFrame, coloc_df: pd.DataFrame):
    rel_slowdown_s = calculate_slowdown(iso_df, coloc_df)
    ax.barh(y_axis, rel_slowdown_s, label="Relative Slowdown", color="C0")
    ax.set_xlim(left=1.0)
    ax.set_xlabel("Relative Slowdown")


def plot(args, iso_df: pd.DataFrame, coloc_df: pd.DataFrame, interf_kernel: dict):
    plt.rcParams.update({"font.size": 18})
    fig, lat_ax = plt.subplots(figsize=(10,15))
    metric_ax = lat_ax.twiny()

    # reverse y-axis to have order of kernels top down
    y_axis = list(reversed(np.arange(len(iso_df))))
    kernel_names = [ik[:25] for ik in iso_df[KERNEL_NAME].tolist()]
    lat_ax.set_yticks(y_axis)
    lat_ax.set_yticklabels(kernel_names)

    if args.rel_slowdown:
        hbar_rel_slowdown(lat_ax, y_axis, iso_df, coloc_df)
    else:
        hbar_abs_latency(lat_ax, y_axis, iso_df, coloc_df)

    # add e2e latency in text box in right bottom corner
    e2e_latency_iso = (iso_df[END].max() - iso_df[START].min())
    e2e_latency_coloc = (coloc_df[END].max() - coloc_df[START].min())
    tot_kernels_iso = iso_df[DURATION].sum()
    tot_kernels_coloc = coloc_df[DURATION].sum()
    slowdown = e2e_latency_coloc / e2e_latency_iso
    tot_kernels_slowdown = tot_kernels_coloc / tot_kernels_iso
    textstr = f"e2e latency (iso): {e2e_latency_iso:.2f} ms\n"
    textstr += f"e2e latency (coloc): {e2e_latency_coloc:.2f} ms\n"
    textstr += f"slowdown: {slowdown:.2f}x\n"
    textstr += f"total kernels (iso): {tot_kernels_iso:.2f} ms\n"
    textstr += f"total kernels (coloc): {tot_kernels_coloc:.2f} ms\n"
    textstr += f"total kernels slowdown: {tot_kernels_slowdown:.2f}x\n"

    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    lat_ax.text(
        0.95, 0.05, textstr, transform=lat_ax.transAxes, fontsize=14,
        verticalalignment='bottom', horizontalalignment='right', bbox=props
    )

    if args.metric == "waves_per_sm":
        iso_waves, coloc_waves = calculate_waves_per_sm(iso_df, coloc_df, interf_kernel, args.gpu)
        metric_ax.plot(iso_waves, y_axis, label="Waves per SM (Isolation)", color="C2", marker="o")
        metric_ax.plot(coloc_waves, y_axis, label="Waves per SM (Colocation)", color="C3", marker="o")
        metric_ax.set_xlabel("Waves per SM")
    elif args.metric is not None:
        assert args.ncu_profile is not None, f"To plot metric {args.metric}, you need to specify the ncu_profile"
        metric_code = metrics[args.metric]
        metrics_df = read_ncu(args.ncu_profile)
        metric_ax.plot(metrics_df[metric_code], y_axis, label=args.metric, color="C2", marker="o")
        metric_ax.set_xlabel(args.metric)

    handles, labels = lat_ax.get_legend_handles_labels()
    if args.metric is not None:
        metric_handles, metric_labels = metric_ax.get_legend_handles_labels()
        handles.extend(metric_handles)
        labels.extend(metric_labels)

    plt.legend(handles, labels)
    plt.tight_layout()
    
    plot_name = f"{args.plot_name}.png" if not args.rel_slowdown else f"{args.plot_name}_rel.png"
    plt.savefig(plot_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--isolation_trace", type=str, required=True, help="Nsys trace when running in isolation [sqlite format]")
    parser.add_argument("--colocation_trace", type=str, required=True, help="Nsys trace when running under colocation [sqlite format]")
    parser.add_argument("--ncu_profile", type=str, help="NCU profile of the llm model in csv")
    parser.add_argument("--metric", type=str, help="Metric to plot next to slowdown")
    parser.add_argument("--plot_name", type=str, help="Output directory for the plot")
    parser.add_argument("--gpu", type=str, default="rtx3090", help="GPU type for device properties")
    parser.add_argument("--rel_slowdown", action="store_true", help="Plot relative slowdown instead of absolute slowdown")
    args = parser.parse_args()

    iso_df = read_and_preprocess_nsys(args.isolation_trace)
    coloc_df = read_and_preprocess_nsys(args.colocation_trace)
    interf_kernel, coloc_df = separate_interference_kernel(coloc_df)

    plot(args, iso_df, coloc_df, interf_kernel)