import pandas as pd
import argparse
import math
import matplotlib.pyplot as plt

offset = 0
decode_start_id = 402 # TODO: this is the first decode kernel, adapt based on your use case

def read_nsys(df):
    kernels = []
    for _, row in df.iterrows():
        if ('CUDA memset' not in row['Name']) and ('CUDA memcpy' not in row['Name']):
            kernels.append([
                row['Name'],
                row['Start (ns)']/1e6,
                row['Duration (ns)']/1e6 # convert to ms
                # [row['GrdX'], row['GrdY'], row['GrdZ']],
                # [row['BlkX'], row['BlkY'], row['BlkZ']]
            ])
    kernels = kernels[offset:]
    return kernels


def plot_metric(trace, nsys_data, average_prefill, average_decode, output_dir, metric, batch_size):

    new_times = []
    new_values = []
    for point in trace:
        new_times.append(point[0])
        new_times.append(point[0])
        new_times.append(point[1])

        new_values += [0, point[2], point[2]]

    fig, ax1 = plt.subplots(figsize=(20,6))

    ax1.step(new_times, new_values)

    decode_start_point = nsys_data[decode_start_id][1] - nsys_data[0][1]
    ax1.vlines(x=decode_start_point, ymin=0, ymax=100, color='black', linewidth=3, linestyles="dashed")

    trace_end = nsys_data[-1][1] - nsys_data[0][1]
    ax1.hlines(y=average_prefill, xmin=0, xmax=decode_start_point, color='red', linewidth=3, linestyles="dashed")
    ax1.hlines(y=average_decode, xmin=decode_start_point, xmax=trace_end, color='yellow', linewidth=3, linestyles="dashed")


    ax1.set_xlabel('Time (ms)', fontsize=22)
    ax1.set_ylabel(f'{metric}', fontsize=22)
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)

    plt.savefig(f'{output_dir}/{metric}_{batch_size}.png')

def get_trace_df(nsys_data, ncu_data, metric):
    trace_start = nsys_data[0][1]
    trace = []

    for it,row in ncu_data.iterrows():
        start = nsys_data[it][1]-trace_start
        duration = nsys_data[it][2]
        value = row[metric]
        trace.append([start, start+duration, value])

    # get average
    total_duration_prefill = nsys_data[decode_start_id][1] - nsys_data[0][1]
    total_duration_decode = nsys_data[-1][1] - nsys_data[decode_start_id][1]

    sum_duration_prefill = 0
    sum_duration_decode = 0

    metric_prefill = 0
    metric_decode  = 0
    for it,row in ncu_data.iterrows():
        duration = nsys_data[it][2]
        value = row[metric]
        if it < decode_start_id:
            metric_prefill += (value * duration)
            sum_duration_prefill += duration
        else:
            metric_decode += (value * duration)
            sum_duration_decode += duration

    average_prefill = metric_prefill/total_duration_prefill
    average_decode = metric_decode/total_duration_decode

    average_prefill_nogaps = metric_prefill/sum_duration_prefill
    average_decode_nogaps = metric_decode/sum_duration_decode

    print(f"AVERAGE PREFILL IS {average_prefill}, AVERAGE DECODE IS {average_decode}")
    print(f"AVERAGE PREFILL - NO GAPS IS {average_prefill_nogaps}, AVERAGE DECODE IS {average_decode_nogaps}")

    return trace, average_prefill, average_decode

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
    parser.add_argument('--batch_size', type=int, required=True,
                            help='Bsize')
    args = parser.parse_args()

    df_nsys = pd.read_csv(args.nsys_file)
    df_ncu = pd.read_csv(args.ncu_file, index_col=0)
    df_ncu = df_ncu.iloc[offset:].reset_index()

    print(df_ncu)

    nsys_data = read_nsys(df_nsys)
    valid_metrics = list(df_ncu.columns)[2:] # ignore kernel name + ncu duration

    if args.metric not in valid_metrics:
        print(f"Not a valid metric: Available metrics are: {valid_metrics}")
        exit(1)

    assert len(nsys_data) == len(df_ncu)

    trace, average_prefill, average_decode = get_trace_df(nsys_data, df_ncu, args.metric)
    #print(f"trace is {trace}")
    plot_metric(trace, nsys_data, average_prefill, average_decode, args.output_dir, args.metric, args.batch_size)