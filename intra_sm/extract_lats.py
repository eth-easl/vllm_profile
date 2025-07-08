import argparse
import numpy as np
import os
import pandas as pd
import sqlite3

INDEX="index"
KERNEL_NAME="Kernel Name"
START="Start (ms)"
END="End (ms)"
DURATION="Duration (ms)"

interference_kernels = [
    "mul_fp32_ilp4",
    "fma_fp32_ilp1",
    "fma_fp32_ilp2",
    "fma_fp32_ilp3",
    "fma_fp32_ilp4",
    "interf_copy_kernel",
    "sleep_kernel",
]

def read_sqlite_trace(nsys_trace: str) -> pd.DataFrame:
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

    lats_df = pd.DataFrame.from_records([tuple(df[DURATION])], columns=df[KERNEL_NAME])

    return lats_df

def parse_single_layer_traces(folder: str):
    lats = []
    for file in os.listdir(folder):
        if file.endswith(".sqlite"):
            nsys_trace = os.path.join(folder, file)
            lats.append(read_sqlite_trace(nsys_trace))
    
    # Combine all latencies into a single DataFrame
    all_lats_df = pd.concat(lats, ignore_index=True)
    all_lats_df.to_csv(os.path.join(folder, "latencies.csv"), index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_folder", type=str, required=True, help="Folder with profile outputs")
    args = parser.parse_args()

    parse_single_layer_traces(args.input_folder)
