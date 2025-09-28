import argparse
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

# (batch_size, prompt_size): (num prefill kernels, num decode tokens)
num_kernels = {
    (1, 100): (29, 29),
    (1, 1000): (27, 29),
    (8, 100): (34, 36),
    (8, 1000): (34, 36),
    (16, 100): (42, 44),
    (16, 1000): (42, 44),
    (8, 16384): (0, 36),
    (8, 1024): (0, 36),
    (16, 1024): (0, 44)
}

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


def extract_last_decode_kernel_lats(args, num_decode_kernels: int):
    lats = []
    for file in os.listdir(args.input_folder):
        if file.endswith(".sqlite"):
            nsys_trace = os.path.join(args.input_folder, file)
            lats_df = read_sqlite_trace(nsys_trace)

            # keep only last decode iteration
            decode_df = lats_df.iloc[:, -num_decode_kernels * (args.num_tokens-1):]

            lats.append(decode_df)

    # Combine all latencies into a single DataFrame
    all_lats_df = pd.concat(lats, ignore_index=True)
    all_lats_df.to_csv(os.path.join(args.input_folder, f"latencies.csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_folder", type=str, required=True, help="Folder to single layer nsys traces")
    parser.add_argument("--batch_size", type=int, required=True, help="Batch size used in the trace")
    parser.add_argument("--prompt_size", type=int, required=True, help="Prompt size used in the trace")
    parser.add_argument("--num_tokens", type=int, default=2, help="Number of tokens generated per request")
    parser.add_argument("--decode", action="store_true", help="Extract latencies for decode kernels only")
    args = parser.parse_args()

    num_prefill_kernels, num_decode_kernels = num_kernels.get((args.batch_size, args.prompt_size), (None, None))
    assert num_decode_kernels is not None, f"Number of prefill and decode kernels unknown for batch size {args.batch_size} and prompt size {args.prompt_size}"

    if args.decode:
        extract_last_decode_kernel_lats(args, num_decode_kernels)
