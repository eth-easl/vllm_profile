import pandas as pd
import argparse
import math
import matplotlib.pyplot as plt

def read_nsys(df):
    kernels = []
    for _, row in df.iterrows():
        if ('CUDA memset' not in row['Name']) and ('CUDA memcpy' not in row['Name']):
            kernels.append([
                row['Name'],
                row['Start (ns)'],
                row['Duration (ns)']
            ])
    return kernels


def plot_metric(trace, output_dir, metric):

    new_times = []
    new_values = []
    for point in trace:
        new_times.append(point[0])
        new_times.append(point[0])
        new_times.append(point[1])

        new_values += [0, point[2], point[2]]

    print(new_times, new_values)

    fig, ax1 = plt.subplots(figsize=(20,6))

    ax1.step(new_times, new_values)

    ax1.set_xlabel('Time (ns)', fontsize=22)
    ax1.set_ylabel(f'{metric}', fontsize=22)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)

    plt.savefig(f'{output_dir}/{metric}.png')

def get_trace_df(nsys_data, ncu_data, metric):
    trace_start = nsys_data[0][1]
    trace = []

    for it,row in ncu_data.iterrows():
        start = nsys_data[it][1]-trace_start
        duration = nsys_data[it][2]
        value = row[metric]
        trace.append([start, start+duration, value])

    return trace

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--ncu_file', type=str, required=True,
                            help='NCU file')
    parser.add_argument('--nsys_file', type=str, required=True,
                            help='NSYS file')
    parser.add_argument('--output_dir', type=str, required=True,
                            help='Output Dir')
    parser.add_argument('--metric', type=str, required=True,
                            help='Metric to get')
    args = parser.parse_args()

    df_nsys = pd.read_csv(args.nsys_file)
    df_ncu = pd.read_csv(args.ncu_file, index_col=0)

    nsys_data = read_nsys(df_nsys)
    valid_metrics = list(df_ncu.columns)[2:] # ignore kernel name + ncu duration

    if args.metric not in valid_metrics:
        print(f"Not a valid metric: Available metrics are: {valid_metrics}")
        exit(1)

    assert len(nsys_data) == len(df_ncu)

    trace = get_trace_df(nsys_data, df_ncu, args.metric)
    print(f"trace is {trace}")
    plot_metric(trace, args.output_dir, args.metric)