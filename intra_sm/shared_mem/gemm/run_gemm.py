import argparse
import json
import numpy as np
import torch

from vllm.interference.inter_funcs import SharedMemCopyKernel, GlobalData

def read_config(config_file):
    with open(config_file, 'r') as f:
        config_dict = json.load(f)
    return config_dict


def alloc_mats(dim1, dim2, dim3):
    mat1 = torch.randn(dim1, dim2, pin_memory=True).cuda(non_blocking=True)
    mat2 = torch.randn(dim2, dim3, pin_memory=True).cuda(non_blocking=True)
    return mat1, mat2


def run_gemm_kernel(mat1, mat2, num_runs, stream):
    print(f"Running GEMM alone for {num_runs} runs")

    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_runs)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_runs)]

    with torch.cuda.stream(stream):
        for i in range(num_runs):
            start_events[i].record()
            _ = torch.mm(mat1, mat2)
            end_events[i].record()
    
    stream.synchronize()

    lats = [start_events[i].elapsed_time(end_events[i]) for i in range(num_runs)]

    avg_lat = np.mean(lats)
    p50_lat = np.quantile(lats, 0.5)
    p90_lat = np.quantile(lats, 0.9)
    p95_lat = np.quantile(lats, 0.95)

    print(f"GEMM Kernel - P50 Latency: {p50_lat:.2f} ms")
    print("-" * 50)

    return p50_lat


def main(m: int, n: int, k: int, shared_lib: str, num_floats: int, stride: int, num_runs: int, num_tb: int, num_threads_per_tb: int, run_alone: bool):
    # initialize global data to create two streams, don't sue gcontexts since intra-SM
    global_data = GlobalData(shared_lib, use_gcontexts=False)

    # get stream for the gemm operator, use stream index 0
    gemm_stream_ptr = global_data.get_stream_ptr(0)
    gemm_stream = torch.cuda.get_stream_from_external(gemm_stream_ptr)
    
    # initialize shared memory kernel for interference
    shared_mem_kernel = SharedMemCopyKernel(
        num_floats=num_floats,
        shared_lib=shared_lib,
        global_data=global_data,
        idx=1,  # use stream index 1 for interference kernel
    )

    # initialize matrices for GEMM
    mat1, mat2 = alloc_mats(m, k, n)

    # run GEMM alone
    p50_iso = run_gemm_kernel(mat1, mat2, num_runs, gemm_stream)

    if not run_alone:
        # run colocated, launch long running shared memory kernel
        shared_mem_kernel.run(
            num_tb=num_tb,
            num_threads_per_block=num_threads_per_tb,
            dynamic_shared_mem=num_floats * 2, # each float has src and dst
            stride=stride,
            num_itrs=1000000 # number of iterations inside the kernel, update to ensure interference runs throughout entire GEMMs
        )

        p50_col = run_gemm_kernel(mat1, mat2, num_runs, gemm_stream)

        slowdown_p50 = p50_col / p50_iso

        print(f"Stride {stride} Slowdown - P50: {slowdown_p50:.2f}x")

        # to ensure the entire interference kernel was caught, we synchronize here once more
        torch.cuda.synchronize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, default=1024, help="Dimension of the m x n x k GEMM operation")
    parser.add_argument("--n", type=int, default=1024, help="Dimension of the m x n x k GEMM operation")
    parser.add_argument("--k", type=int, default=1024, help="Dimension of the m x n x k GEMM operation")
    parser.add_argument("--shared_lib", type=str, default="/home/elpaul/vllm_profile/vllm/interference/build/libinterference_kernels.so", help="Path to the shared library for interference kernels")
    parser.add_argument("--num_floats", type=int, default=1024, help="Number of floats to copy within shared memory")
    parser.add_argument("--stride", type=int, default=1, help="Stride for shared memory copy kernel")
    parser.add_argument("--num_tb", type=int, default=132, help="Number of thread blocks for the shared memory kernel")
    parser.add_argument("--num_threads_per_tb", type=int, default=1024, help="Number of threads per block for the shared memory kernel")
    parser.add_argument("--num_runs", type=int, default=10, help="Number of runs for latency measurement")
    parser.add_argument("--run_alone", action="store_true", help="Whether to run GEMM alone without interference")
    args = parser.parse_args()

    main(
        m=args.m,
        n=args.n,
        k=args.k,
        shared_lib=args.shared_lib,
        num_floats=args.num_floats,
        stride=args.stride,
        num_runs=args.num_runs,
        num_tb=args.num_tb,
        num_threads_per_tb=args.num_threads_per_tb,
        run_alone=args.run_alone
    )
