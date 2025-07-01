import argparse
import matplotlib.pyplot as plt
import os
import pandas as pd
import sqlite3

KERNEL_NAME = "kernel_name"
START = "start"
END = "end"
DURATION = "duration"

def read_sqlite_trace(nsys_trace: str) -> pd.DataFrame:
    conn = sqlite3.connect(nsys_trace)
    df = pd.read_sql("""
        SELECT value AS kernel_name, start, end FROM
        CUPTI_ACTIVITY_KIND_KERNEL kernel_events
        LEFT JOIN StringIds kernel_names ON kernel_events.demangledName = kernel_names.id;
    """, conn)

    df[KERNEL_NAME] = df[KERNEL_NAME]
    df[START] = df[START] / 1e6  # convert to ms
    df[END] = df[END] / 1e6  # convert to ms
    
    # offset start time to 0
    offset = df[START].min()
    df[START] = df[START] - offset
    df[END] = df[END] - offset
    df[DURATION] = df[END] - df[START]
    
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_folder", type=str, default="output/llama/bs_1_ps_1000")
    parser.add_argument("--model", type=str, default="Llama3-8B")
    args = parser.parse_args()
    
    iso_df = read_sqlite_trace(os.path.join(args.input_folder, "iso.sqlite"))
    col_df = read_sqlite_trace(os.path.join(args.input_folder, "col.sqlite"))
    
    # split col_df into interference and model dataframe
    mask = col_df[KERNEL_NAME].apply(lambda x: "sleep_kernel" in x)
    model_col_df = col_df[~mask].reset_index(drop=True)
    sleep_col_df = col_df[mask].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7.5, 2))
    
    ax.set_yticks([0.5, 1.5, 3.5])
    ax.set_yticklabels([args.model, "Sleep Kernel", args.model])
    ax.set_xlabel("Time (ms)")
    # ax.set_title(f"3 decoding steps of {args.model} in isolation and colocation")
    ax.barh(y=0.5, left=model_col_df[START], width=model_col_df[DURATION], height=0.5, color="blue")
    ax.barh(y=1.5, left=sleep_col_df[START], width=sleep_col_df[DURATION], height=0.5, color="red")
    ax.barh(y=3.5, left=iso_df[START], width=iso_df[DURATION], height=0.5, color="green")
    ax.axhline(y=2.7, color='black', linestyle='--', linewidth=0.5)  # dotted line for separation
    ax.set_ylim(0, 4.7)
    ax.set_xlim(0, max(iso_df[END].max(), model_col_df[END].max(), sleep_col_df[END].max()) + 1)
    
    ax.text(ax.get_xlim()[1] / 2, 4.2, "Isolation", fontsize=10, ha='center', va='center', color='black')
    ax.text(ax.get_xlim()[1] / 2, 2.2, "Colocation", fontsize=10, ha='center', va='center', color='black')

    plt.tight_layout()
    plt.savefig(os.path.join(args.input_folder, "trace.png"), dpi=300)
    # print(f"ISO trace: {iso_df} kernels")
    # print(f"Model COL trace: {model_col_df} kernels")
    # print(f"Sleep COL trace: {sleep_col_df} kernels")