import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sqlite3

INDEX="index"
KERNEL_NAME="Kernel Name"
START="Start (ms)"
END="End (ms)"
DURATION="Duration (ms)"
IPC="sm__inst_issued.avg.per_cycle_active"

interference_kernels = [
    "mul_fp32_ilp4",
    "fma_fp32_ilp1",
    "fma_fp32_ilp2",
    "fma_fp32_ilp3",
    "fma_fp32_ilp4",
    "interf_copy_kernel",
    "sleep_kernel",
]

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
    df = pd.read_csv(ncu_profile)
    metrics_df = df.pivot_table(
        index=["ID", "Kernel Name"],
        columns="Metric Name",
        values="Metric Value",
        aggfunc="first"
    ).reset_index().drop(columns=["ID"])
    return metrics_df


def plot_abs_lats(ax, lats: dict, bar: bool = False):
    lats_order = ["ilp4", "ilp3", "ilp2", "ilp1", "iso"]
    num_kernels = len(list(lats.values())[0])
    x = range(num_kernels)

    for lo in lats_order:
        if lo in lats:
            if bar:
                ax.bar(x, lats[lo], label=lo)
            else:
                ax.plot(x, lats[lo], label=lo, marker="o", markersize=3)

    # create x-ticks with 6 evenly spaced labels between 0 and num_kernels
    xticks = np.linspace(0, num_kernels-1, 6).astype(int)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"K{i+1}" for i in xticks])

    ax.set_xlabel("Kernel")
    ax.set_ylabel("Kernel Latency [ms]")

    # y-axis to be log scale
    # ax.set_yscale('log')


def plot_rel_slowdown_lats():
    pass


def plot_metric(ax, metric: list, label: str, bar: bool = False):
    x = range(len(metric))
    if bar:
        ax.bar(x, metric, label=label, color="black", alpha=0.3)
    else:
        ax.plot(x, metric, label=label, color="black", linestyle="--", marker="o", markersize=3)
    ax.set_ylabel(label)


if __name__ == "__main__":
    # traces to plot, expected in sqlite format
    traces = ["iso", "ilp2", "ilp4"]

    # read all the nsys traces and extract kernel latencies    
    lats = {}
    for trace in traces:
        lats[trace] = read_sqlite_trace(f"{trace}.sqlite")
    
    # read decode kernel NCU metrics
    decode_metrics_df = read_ncu("ncu_metrics.csv")
    kernel_names = decode_metrics_df[KERNEL_NAME].tolist()
    kernel_metric = decode_metrics_df[IPC].tolist()

    # IMPORTANT: we rely on the order of kernels to be consistent across traces to merge ncu to nsys
    fig, lat_ax = plt.subplots(figsize=(8, 2.5))
    metric_ax = lat_ax.twinx()

    plot_lats_in_bar = True
    plot_abs_lats(lat_ax, lats, plot_lats_in_bar)
    plot_metric(metric_ax, kernel_metric, "IPC (inst/cycle)", not plot_lats_in_bar)

    # set limit IPCs for the traces
    metric_ax.axhline(4-2.06, color="black", linestyle="--", label="ilp2 IPC limit")
    metric_ax.axhline(4-3.45, color="black", linestyle=":", label="ilp4 IPC limit")
    # ipcs = [2.06, 3.45]
    # for ipc in ipcs:
    #     ipc_lim = 4 - ipc
    #     metric_ax.axhline(ipc_lim, color="black", linestyle="--")

    # adjust figure on left and make space for legend
    lat_handles, lat_labels = lat_ax.get_legend_handles_labels()
    met_handles, met_labels = metric_ax.get_legend_handles_labels()
    handles = lat_handles + met_handles
    labels = lat_labels + met_labels
    plt.legend(handles, labels, loc="center left", bbox_to_anchor=(1.1, 0.5))

    plt.title("Kernel Latencies for Gemma3-1B Decode with single hidden layer")
    plt.tight_layout()
    plt.savefig("lats.png")