import argparse
import matplotlib.pyplot as plt
import os
import pandas as pd

scaling_factor = {"Kbyte": 2**10, "Mbyte": 2**20, "Gbyte": 2**30}

def read_lats(files):
    lats_1_iso = []
    lats_2_iso = []
    lats_1_col = []
    lats_2_col = []
    for f in files:
        mb = round(
            int(f.split("_")[-1].split(".txt")[0]) * 4 / 1024 / 1024, 2
        )  # Convert bytes to MB

        with open(os.path.join(args.input_folder, f), "r") as file:
            for line in file.readlines():
                if "P90 latency for CopyKernel 1 alone" in line:
                    p90_alone_1 = float(
                        line.strip().split(": ")[1].split(" ms")[0]
                    )
                if "P90 latency for CopyKernel 1 colocated" in line:
                    p90_colocated_1 = float(
                        line.strip().split(": ")[1].split(" ms")[0]
                    )
                if "P90 latency for CopyKernel 2 alone" in line:
                    p90_alone_2 = float(
                        line.strip().split(": ")[1].split(" ms")[0]
                    )
                if "P90 latency for CopyKernel 2 colocated" in line:
                    p90_colocated_2 = float(
                        line.strip().split(": ")[1].split(" ms")[0]
                    )

        lats_1_iso.append((mb, p90_alone_1))
        lats_1_col.append((mb, p90_colocated_1))
        lats_2_iso.append((mb, p90_alone_2))
        lats_2_col.append((mb, p90_colocated_2))

    # sort the lists by the first element (MB size)
    lats_1_iso = sorted(lats_1_iso, key=lambda x: x[0])
    lats_1_col = sorted(lats_1_col, key=lambda x: x[0])
    lats_2_iso = sorted(lats_2_iso, key=lambda x: x[0])
    lats_2_col = sorted(lats_2_col, key=lambda x: x[0])

    slowdown_1 = {
        lats_1_col[k][0]: lats_1_col[k][1] / lats_1_iso[k][1]
        for k in range(len(lats_1_iso))
    }
    slowdown_2 = {
        lats_2_col[k][0]: lats_2_col[k][1] / lats_2_iso[k][1]
        for k in range(len(lats_2_iso))
    }

    return slowdown_1, slowdown_2


def read_ncu_metrics(files):
    L2_HIT_RATE = "lts__t_sector_hit_rate.pct"
    L2_THROUGHPUT = "lts__throughput.avg.pct_of_peak_sustained_elapsed"
    MEM_TO_L2="dram__bytes_read.sum"
    L2_TO_L1="lrc__lts2lrc_sectors_op_read.sum"

    metrics_1 = []
    metrics_2 = []

    for f in files:
        mb = round(
            int(f.split("_")[-1].split(".csv")[0]) * 4 / 1024 / 1024, 2
        )  # Convert bytes to MB

        df = pd.read_csv(os.path.join(args.input_folder, f))
        l2_hit_df = df[df["Metric Name"] == L2_HIT_RATE]
        l2_throughput_df = df[df["Metric Name"] == L2_THROUGHPUT]
        mem_to_l2_df = df[df["Metric Name"] == MEM_TO_L2]
        l2_to_l1_df = df[df["Metric Name"] == L2_TO_L1]

        metrics_1.append(
            (
                mb,
                l2_hit_df["Metric Value"].values[0],
                l2_throughput_df["Metric Value"].values[0],
                l2_to_l1_df["Metric Value"].values[0] * 32 / (mem_to_l2_df["Metric Value"].values[0] * scaling_factor[mem_to_l2_df["Metric Unit"].values[0]]),
            )
        )
        metrics_2.append(
            (
                mb,
                l2_hit_df["Metric Value"].values[1],
                l2_throughput_df["Metric Value"].values[1],
                l2_to_l1_df["Metric Value"].values[1] * 32 / (mem_to_l2_df["Metric Value"].values[1] * scaling_factor[mem_to_l2_df["Metric Unit"].values[1]]),
            )
        )

    # sort the lists by the first element (MB size)
    metrics_1 = sorted(metrics_1, key=lambda x: x[0])
    metrics_2 = sorted(metrics_2, key=lambda x: x[0])

    metrics_1_dict = {
        metrics_1[k][0]: (metrics_1[k][1], metrics_1[k][2], metrics_1[k][3])
        for k in range(len(metrics_1))
    }
    metrics_2_dict = {
        metrics_2[k][0]: (metrics_2[k][1], metrics_2[k][2], metrics_2[k][3])
        for k in range(len(metrics_2))
    }

    return metrics_1_dict, metrics_2_dict


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_folder",
        type=str,
        required=True,
        help="Folder containing the txt files",
    )
    args = parser.parse_args()

    lat_files = sorted(
        [f for f in os.listdir(args.input_folder) if f.endswith(".txt")]
    )
    ncu_files = sorted(
        [f for f in os.listdir(args.input_folder) if f.endswith(".csv")]
    )

    slowdown_1, slowdown_2 = read_lats(lat_files)
    metrics_1, metrics_2 = read_ncu_metrics(ncu_files)

    fig, lat_ax = plt.subplots(figsize=(6, 2.5))
    metric_ax = lat_ax.twinx()

    # plot latencies
    lat_ax.bar(
        range(len(slowdown_1)),
        list(slowdown_1.values()),
        label="Slowdown\nwhen colocated",
        alpha=0.7,
    )
    # lat_ax.plot(list(slowdown_2.keys()), list(slowdown_2.values()), label="Slowdown CopyKernel 2", marker='o')

    # xtick_labels = [f"{mb} MB" for mb in slowdown_1.keys()]
    xtick_labels = [int(mb) for mb in slowdown_1.keys()]
    lat_ax.set_xticks(range(len(xtick_labels)), xtick_labels)
    # lat_ax.set_xticklabels(xtick_labels, rotation=45)
    lat_ax.set_xlabel("Array Input/Output Size [MB]")
    lat_ax.set_ylabel("Slowdown [col/iso]")

    # plot ncu metrics
    metric_ax.plot(
        range(len(metrics_1)),
        [m[0] for m in metrics_1.values()],
        label="L2 Hit Rate\nin isolation [%]",
        marker="o",
        markersize=4,
        color="black",
    )
    # metric_ax.plot(list(metrics_2.keys()), [m[0] for m in metrics_2.values()], label="L2 Hit Rate CopyKernel 2", linestyle='--', color='tab:green')
    # metric_ax.plot(
    #     range(len(metrics_1)),
    #     [m[1] for m in metrics_1.values()],
    #     label="L2 Throughput\nin isolation [%]",
    #     marker="x",
    #     color="black",
    # )
    # metric_ax.plot(list(metrics_2.keys()), [m[1] for m in metrics_2.values()], label="L2 Throughput CopyKernel 2", linestyle=':', color='tab:red')
    ratios = [m[2] / max(metrics_1.values(), key=lambda x: x[2])[2] * 100 for m in metrics_1.values()]
    print(ratios)
    metric_ax.plot(
        range(len(metrics_1)),
        ratios,
        label="Loaded Bytes Ratio\n[L2/Mem]",
        marker="x",
        color="black",
    )

    metric_ax.set_ylabel("L2 Hit Rate\nLoaded Bytes Ratio")
    metric_ax.set_ylim(0, 110)  # Assuming hit rate is

    metric_handles, metric_labels = metric_ax.get_legend_handles_labels()
    lat_handles, lat_labels = lat_ax.get_legend_handles_labels()
    lat_ax.legend(
        lat_handles + metric_handles,
        lat_labels + metric_labels,
        bbox_to_anchor=(0.5, 1.05),
        loc="lower center",
        ncols=3,
    )

    plt.tight_layout()
    plt.savefig(os.path.join(args.input_folder, "l2_colocation_plot.png"), dpi=500)
