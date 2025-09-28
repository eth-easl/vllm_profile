import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sqlite3

INDEX="index"
KERNEL_NAME="Kernel Name"
START="Start (ms)"
END="End (ms)"
DURATION="Duration (ms)"
MEM="Memory Throughput"
L2_Thr="L2 Cache Throughput"
L2_Hit="L2 Hit Rate"

interference_kernels = [
    "mul_fp32_ilp4",
    "fma_fp32_ilp1",
    "fma_fp32_ilp2",
    "fma_fp32_ilp3",
    "fma_fp32_ilp4",
    "interf_copy_kernel",
    "sleep_kernel",
]

traces = ["iso", "mem136"]
lats_order = ["mem136", "mem102" , "mem68", "mem34", "iso"]

patterns = [ "/" ,  "|", "\\" , "-" , "x" , "*", "o", "O", ".", "*" ]
fontsize = 14

def read_sqlite_trace(nsys_trace: str) -> list:
    conn = sqlite3.connect(nsys_trace)
    df = pd.read_sql("""
        SELECT * FROM
        CUPTI_ACTIVITY_KIND_KERNEL kernel_events
        LEFT JOIN StringIds kernel_names ON kernel_events.demangledName = kernel_names.id;
    """, conn)

    df[KERNEL_NAME] = df["value"]
    df[START] = df["start"] / 1e6  # convert to ms
    df[END] = df["end"] / 1e6  # convert to ms
    df[DURATION] = df[END] - df[START]

    # drop interference kernel
    mask = df[KERNEL_NAME].apply(lambda x: any(ik in x for ik in interference_kernels))
    df = df[~mask].reset_index(drop=True)

    return df[DURATION].to_list()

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


def plot_abs_lats(ax, lats: dict, bar: bool = False, log_scale: bool = False):
    num_kernels = len(list(lats.values())[0])
    x = range(num_kernels)

    for i,lo in enumerate(lats_order):
        print(i)
        if lo in lats:
            print(lo, sum(lats[lo]))
            label_new=lo.replace("mem", "copy")
            if label_new=="iso":
                label_new="isolation"

            if bar:
                ax.bar(x, lats[lo], label=label_new, hatch=patterns[i])
            else:
                ax.plot(x, lats[lo], label=lo, marker="o", markersize=3)

    # create x-ticks with 6 evenly spaced labels between 0 and num_kernels
    xticks = np.linspace(0, num_kernels-1, 6).astype(int)
    ax.set_xticks(xticks)
    # ax.set_xticklabels([f"K{i+1}" for i in xticks])

    # ax.set_xlabel("Kernel")
    # ax.set_ylabel("Kernel Latency [ms]")

    ax.set_xticklabels([f"K{i + 1}" for i in xticks], fontsize=fontsize)

    ax.set_xlabel("Kernel", fontsize=fontsize)
    ax.set_ylabel("Kernel Latency [ms]", fontsize=fontsize)
    ax.tick_params(axis='both', which='major', labelsize=fontsize)

    # y-axis to be log scale
    if log_scale:
        ax.set_yscale('log')

def plot_rel_slowdown_lats(ax, lats: dict):
    iso_lats = lats.pop("iso")
    lats_order.remove("iso")
    num_kernels = len(iso_lats)

    for lo in lats_order:
        print(len(lats[lo]), len(iso_lats))
        print(lo, lats[lo], iso_lats)
        rel_slowdown = np.array(lats[lo]) / np.array(iso_lats)
        ax.bar(range(num_kernels), rel_slowdown, label=lo)

    ax.hlines(y=1, xmin=0, xmax=num_kernels, color='black')
    # create x-ticks with 6 evenly spaced labels between 0 and num_kernels
    xticks = np.linspace(0, num_kernels-1, 6).astype(int)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"K{i+1}" for i in xticks], fontsize=fontsize)
    ax.set_ylim(0)

    ax.set_xlabel("Kernel")
    ax.set_ylabel("Kernel Slowdown relative to iso")


def plot_metric(ax, metric_name: str, metric: list, bar: bool = False, color="black", marker='o'):
    label = "Utilization [%]"
    #label = "L2 Hit Rate [%]"
    x = range(len(metric))
    if bar:
        ax.bar(x, metric, label=metric_name, color=color, alpha=0.3)
    else:
        ax.plot(x, metric, label=metric_name, color=color, linestyle="--", marker=marker, markersize=3, )
    ax.set_ylabel(label, fontsize=fontsize)
    ax.tick_params(axis='both', which='major', labelsize=fontsize)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_folder", type=str, required=True, help="Folder with mem output latencies")
    parser.add_argument("--ncu_profile", type=str, required=True, help="Path to the ncu profile csv file")
    parser.add_argument("--abs_lat", action="store_true", help="Plot absolute latencies")
    parser.add_argument("--rel_slowdown", action="store_true", help="Plot relative slowdown latencies")
    parser.add_argument("--log", action="store_true", help="Use log scale for y-axis")
    parser.add_argument("--bar", action="store_true", help="Plot latencies in bar chart")
    args = parser.parse_args()

    # traces to plot, expected in sqlite format
    lats = {}
    for trace in traces:
        # read all the nsys traces and calculate median for each kernel
        trace_path = os.path.join(args.input_folder, trace, "latencies.csv")
        lats_df = pd.read_csv(trace_path)
        lats[trace.split("_")[-1]] = lats_df.quantile(0.95, axis=0).to_list()

    # read decode kernel NCU metrics
    decode_metrics_df = read_ncu(args.ncu_profile)
    #print(decode_metrics_df[IPC])
    kernel_names = decode_metrics_df[KERNEL_NAME].tolist()
    kernel_metric_mem = decode_metrics_df[MEM].tolist()
    kernel_metric_mem = [float(x) for x in kernel_metric_mem]

    kernel_metric_l2_hit = decode_metrics_df[L2_Hit].tolist()
    kernel_metric_l2_hit = [float(x) for x in kernel_metric_l2_hit]

    kernel_metric_l2_thr = decode_metrics_df[L2_Thr].tolist()
    kernel_metric_l2_thr = [float(x) for x in kernel_metric_l2_thr]

    # IMPORTANT: we rely on the order of kernels to be consistent across traces to merge ncu to nsys
    fig, lat_ax = plt.subplots(figsize=(8, 3.5))
    metric_ax = lat_ax.twinx()

    if args.rel_slowdown:
        plot_rel_slowdown_lats(lat_ax, lats)
        #plot_metric(metric_ax, "L2 Hit Rate", kernel_metric_l2_hit, not args.bar, color='blue', marker='*')
        plot_metric(metric_ax, "L2 Throughput", kernel_metric_l2_thr, not args.bar, color='darkred', marker='o')
        plot_metric(metric_ax, "DRAM Throughput", kernel_metric_mem, not args.bar, color='black', marker='s')

        plot_name = "rel_slowdown_lats.png"
    else:
        plot_abs_lats(lat_ax, lats, args.bar, args.log)
        #plot_metric(metric_ax, "L2 Hit Rate", kernel_metric_l2_hit, not args.bar, color='blue', marker='*')
        plot_metric(metric_ax, "L2 Throughput", kernel_metric_l2_thr, not args.bar, color='darkred', marker='o')
        plot_metric(metric_ax, "DRAM Throughput", kernel_metric_mem, not args.bar, color='black', marker='s')

        plot_name = "abs_lats" if not args.log else "abs_lats_log"
        plot_name = f"{plot_name}.png" if not args.bar else f"{plot_name}_bar.png"

    # # set limit IPCs for the traces
    # metric_ax.axhline(4-2.06, color="black", linestyle="--", label="ilp2 IPC limit")
    # metric_ax.axhline(4-3.45, color="black", linestyle=":", label="ilp4 IPC limit")

    # adjust figure on left and make space for legend
    lat_handles, lat_labels = lat_ax.get_legend_handles_labels()
    met_handles, met_labels = metric_ax.get_legend_handles_labels()
    handles = lat_handles + met_handles
    labels = lat_labels + met_labels
    plt.legend(handles, labels, loc="center left", bbox_to_anchor=(-0.025, 1.2), ncols=3, fontsize=fontsize)

    #plt.title("LLAMA-3.1-8B Decode with single hidden layer")
    plt.tight_layout()
    plt.savefig(os.path.join(args.input_folder, plot_name))