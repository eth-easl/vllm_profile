import pandas as pd
import argparse
import math

# for sanity check

def get_kernels(df):
    kernels = []
    for _, row in df1.iterrows():
        if ('CUDA memset' not in row['Name']) and ('CUDA memcpy' not in row['Name']):
            kernels.append([
                row['Name'],
                [row['GrdX'], row['GrdY'], row['GrdZ']],
                [row['BlkX'], row['BlkY'], row['BlkZ']]]
            )
    return kernels

def check_kernels_same(df1, df2):
    kernels1 = get_kernels(df1)
    kernels2 = get_kernels(df2)

    assert len(kernels1) == len(kernels2), "Traces have different size!"
    for i in range(len(kernels1)):
        assert kernels1[i] == kernels2[i], f"Found difference at {i} point"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--nsys_file_1', type=str, required=True,
                            help='Nsys file 1')
    parser.add_argument('--nsys_file_2', type=str, required=True,
                            help='Nsys file 2')
    args = parser.parse_args()
    df1 = pd.read_csv(args.nsys_file_1)
    df2 = pd.read_csv(args.nsys_file_2)

    check_kernels_same(df1, df2)
