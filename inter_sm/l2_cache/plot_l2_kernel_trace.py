import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sqlite3

INDEX = "index"
KERNEL_NAME = "Kernel Name"
START = "Start (ms)"
END = "End (ms)"
DURATION = "Duration (ms)"
L2_Thr = "lts__throughput.avg.pct_of_peak_sustained_elapsed"
L2_Hit = "lts__t_sector_hit_rate.pct"
MEM_TO_L2 = "dram__bytes_read.sum"
L2_TO_L1 = "lrc__lts2lrc_sectors_op_read.sum"

unit_conv = {"Kbyte": 2**10, "Mbyte": 2**20, "Gbyte": 2**30}

traces = [4194304, 1048576, "iso"]
# traces = [12582912, 8388608, 4194304, 2097152, "iso"]
colors = {trace: f"C{i}" for i, trace in enumerate(traces)}

def read_ncu(ncu_profile: str) -> pd.DataFrame:
    # FIXME
    df = pd.read_csv(ncu_profile)

    # multiply the MEM_TO_L2 columns by the unit conversion factor
    # for all other columns simply convert to float and multiply by the unit conversion factor
    df["Metric Value"] = df.apply(
        lambda row: float(row["Metric Value"])
        * unit_conv.get(row["Metric Unit"], 1),
        axis=1,
    )

    metrics_df = (
        df.pivot_table(
            index=["ID", "Kernel Name"],
            columns="Metric Name",
            values="Metric Value",
            aggfunc="first",
        )
        .reset_index()
        .drop(columns=["ID"])
    )
    return metrics_df


def plot_abs_lats(
    ax,
    lats: dict,
    bar: bool = False,
    log_scale: bool = False,
    sort_lats: bool = False,
):
    num_kernels = len(list(lats.values())[0])

    if sort_lats:
        # plot the largest latency first, to ensure all bars are visible
        for i in range(num_kernels):
            l = [(lats[trace][i], trace) for trace in traces if trace in lats]

            sorted_l = sorted(l, key=lambda x: x[0], reverse=True)
            if bar:
                for lat, lo in sorted_l:
                    ax.bar(i, lat, color=colors[lo])

        ax.legend(
            handles=[
                plt.Rectangle((0, 0), 1, 1, color=colors[trace])
                for trace in traces
                if trace in lats
            ],
            labels=[
                f"{round(int(trace) * 4 / (1024 * 1024), 2)} MB"
                if trace != "iso"
                else "iso"
                for trace in traces
                if trace in lats
            ],
        )
    else:
        # define the order of plotting the latencies
        x = range(num_kernels)
        for trace in traces:
            if bar:
                if trace != "iso":
                    lo_mb = round(int(trace) * 4 / (1024 * 1024), 2)
                    label = f"{lo_mb} MB"
                else:
                    label = "iso"
                ax.bar(
                    x, lats[trace], color=colors[trace], label=label, alpha=0.8
                )
            else:
                ax.plot(x, lats[trace], marker="o", markersize=3)

    # create x-ticks with 6 evenly spaced labels between 0 and num_kernels
    xticks = np.linspace(0, num_kernels - 1, 6).astype(int)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"K{i + 1}" for i in xticks])

    ax.set_xlabel("Kernel")
    ax.set_ylabel("Kernel Latency [ms]")

    # y-axis to be log scale
    if log_scale:
        ax.set_yscale("log")


def plot_rel_slowdown_lats(ax, lats: dict):
    width = 0.4
    iso_lats = lats.pop("iso")
    traces.remove("iso")
    num_kernels = len(iso_lats)
    x = np.arange(num_kernels)

    for i, trace in enumerate(traces):
        print(len(lats[trace]), len(iso_lats))
        rel_slowdown = np.array(lats[trace]) / np.array(iso_lats)
        trace_mb = round(int(trace) * 4 / (1024 * 1024), 2)
        # ax.bar(x+i*width, rel_slowdown, label=f"{trace_mb} MB", width=width)
        ax.bar(x, rel_slowdown, label=f"{trace_mb} MB", alpha=0.8)

    # create x-ticks with 6 evenly spaced labels between 0 and num_kernels
    xticks = np.linspace(0, num_kernels - 1, 6).astype(int)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"K{i + 1}" for i in xticks])
    ax.set_ylim(0)

    ax.set_xlabel("Kernel")
    ax.set_ylabel("Kernel Slowdown relative to iso")


def plot_metric(
    ax, metric_name: str, metric: list, bar: bool = False, color="black"
):
    label = "Utilization [%]"
    # label = "L2 Hit Rate [%]"
    x = range(len(metric))
    if bar:
        ax.bar(x, metric, label=metric_name, color=color, alpha=0.9)
    else:
        ax.plot(
            x,
            metric,
            label=metric_name,
            color=color,
            linestyle="--",
            marker="o",
            markersize=3,
        )
    ax.set_ylabel(label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_folder",
        type=str,
        required=True,
        help="Folder with l2 output latencies",
    )
    parser.add_argument(
        "--ncu_profile",
        type=str,
        required=True,
        help="Path to the ncu profile csv file",
    )
    parser.add_argument(
        "--abs_lat", action="store_true", help="Plot absolute latencies"
    )
    parser.add_argument(
        "--rel_slowdown",
        action="store_true",
        help="Plot relative slowdown latencies",
    )
    parser.add_argument(
        "--log", action="store_true", help="Use log scale for y-axis"
    )
    parser.add_argument(
        "--bar", action="store_true", help="Plot latencies in bar chart"
    )
    parser.add_argument(
        "--sort_lats",
        action="store_true",
        help="Sort latencies by lats before plotting",
    )
    args = parser.parse_args()

    # traces to plot, expected in sqlite format
    lats = {}
    for trace in traces:
        # read all the nsys traces and calculate median for each kernel
        trace_path = os.path.join(
            args.input_folder, f"l2_{trace}", "latencies.csv"
        )
        lats_df = pd.read_csv(trace_path)
        lats[trace] = lats_df.quantile(0.95, axis=0).to_list()

    # read decode kernel NCU metrics
    decode_metrics_df = read_ncu(args.ncu_profile)
    print(decode_metrics_df)
    kernel_names = decode_metrics_df[KERNEL_NAME].tolist()

    kernel_metric_l2_hit = decode_metrics_df[L2_Hit].tolist()
    kernel_metric_l2_hit = [float(x) for x in kernel_metric_l2_hit]

    kernel_metric_l2_thr = decode_metrics_df[L2_Thr].tolist()
    kernel_metric_l2_thr = [float(x) for x in kernel_metric_l2_thr]

    # calculate ratio of loaded bytes from L2 vs memory
    kernel_metric_mem_to_l2 = decode_metrics_df[MEM_TO_L2].tolist()
    kernel_metric_mem_to_l2 = [float(x) for x in kernel_metric_mem_to_l2]

    kernel_metric_l2_to_l1 = decode_metrics_df[L2_TO_L1].tolist()
    kernel_metric_l2_to_l1 = [
        float(x) * 32 for x in kernel_metric_l2_to_l1
    ]  # 32 bytes per sector

    ratio = [
        l2 / mem
        for l2, mem in zip(kernel_metric_l2_to_l1, kernel_metric_mem_to_l2)
    ]

    # print(kernel_metric)

    # IMPORTANT: we rely on the order of kernels to be consistent across traces to merge ncu to nsys
    fig, lat_ax = plt.subplots(figsize=(10, 2.5))
    metric_ax = lat_ax.twinx()

    if args.rel_slowdown:
        plot_rel_slowdown_lats(lat_ax, lats)
        plot_metric(
            metric_ax,
            "L2 Hit Rate",
            kernel_metric_l2_hit,
            not args.bar,
            color="blue",
        )
        # plot_metric(metric_ax, "L2 Throughput", kernel_metric_l2_thr, not args.bar, color='black')
        plot_metric(
            metric_ax, "L2 to L1 Ratio", ratio, not args.bar, color="black"
        )

        plot_name = "rel_slowdown_lats.png"
    else:
        plot_abs_lats(lat_ax, lats, args.bar, args.log, args.sort_lats)
        plot_metric(
            metric_ax,
            "L2 Hit Rate",
            kernel_metric_l2_hit,
            not args.bar,
            color="blue",
        )
        # plot_metric(metric_ax, "L2 Throughput", kernel_metric_l2_thr, not args.bar, color='black')
        plot_metric(
            metric_ax, "L2 to L1 Ratio", ratio, not args.bar, color="black"
        )

        plot_name = "abs_lats" if not args.log else "abs_lats_log"
        plot_name = (
            f"{plot_name}.png" if not args.bar else f"{plot_name}_bar.png"
        )

    # # set limit IPCs for the traces
    # metric_ax.axhline(4-2.06, color="black", linestyle="--", label="ilp2 IPC limit")
    # metric_ax.axhline(4-3.45, color="black", linestyle=":", label="ilp4 IPC limit")

    # adjust figure on left and make space for legend
    lat_handles, lat_labels = lat_ax.get_legend_handles_labels()
    met_handles, met_labels = metric_ax.get_legend_handles_labels()
    handles = lat_handles + met_handles
    labels = lat_labels + met_labels
    plt.legend(handles, labels, loc="center left", bbox_to_anchor=(1.1, 0.5))

    plt.title("LLAMA-3.1-8B Decode with single hidden layer")
    plt.tight_layout()
    plt.savefig(os.path.join(args.input_folder, plot_name))
