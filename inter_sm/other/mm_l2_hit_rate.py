import argparse
import json
import numpy as np
import torch

from vllm.interference.inter_funcs import kernel_name_dict, GlobalData

def read_config(config_file):
    with open(config_file, 'r') as f:
        config_dict = json.load(f)
    return config_dict

def alloc_mats(dim1, dim2, dim3):
    mat1 = torch.randn(dim1, dim2, pin_memory=True).cuda(non_blocking=True)
    mat2 = torch.randn(dim2, dim3, pin_memory=True).cuda(non_blocking=True)
    return mat1, mat2

def run_interf_kernel_alone(kernel, run_args, stream, num_runs):
    print(f"Running {kernel.__class__.__name__} alone for {num_runs} runs")
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    
    lats = []
    for i in range(num_runs):
        start.record(stream)
        kernel.run(**run_args)
        end.record(stream)
        # Synchronize the specific stream instead of all streams
        end.synchronize()

        elapsed_time = start.elapsed_time(end)
        lats.append(elapsed_time)
        print(f"Run {i+1}: {elapsed_time:.2f} ms")

    print(f"P90 latency for {kernel.__class__.__name__} alone: {np.quantile(lats, 0.9):.2f} ms")
    print("-" * 50)

def run_mm_alone(mat1, mat2, stream, num_runs):
    print(f"Running GEMM alone for {num_runs} runs")
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    lats = []
    with torch.cuda.stream(stream):
        for i in range(num_runs):
            start.record()
            torch.mm(mat1, mat2)
            end.record()
            # Synchronize the specific stream instead of all streams
            end.synchronize()

            elapsed_time = start.elapsed_time(end)
            lats.append(elapsed_time)
            print(f"Run {i+1}: {elapsed_time:.2f} ms")

    print(f"P90 latency for GEMM alone: {np.quantile(lats, 0.9):.2f} ms")
    print("-" * 50)


def run_colocated(interf_kernel, interf_stream, interf_args, mat1, mat2, mm_stream, num_runs):
    print(f"Running colocated")
    start_interf = torch.cuda.Event(enable_timing=True)
    end_interf = torch.cuda.Event(enable_timing=True)
    start_mm = torch.cuda.Event(enable_timing=True)
    end_mm = torch.cuda.Event(enable_timing=True)
    
    lats_interf = []
    lats_mm = []
    for i in range(num_runs):

        # launch interf kernel first
        start_interf.record(interf_stream)
        interf_kernel.run(**interf_args)
        end_interf.record(interf_stream)

        # start workload kernel second
        with torch.cuda.stream(mm_stream):
            start_mm.record()
            torch.mm(mat1, mat2)
            end_mm.record()

        # Make sure both streams have completed before measuring time
        end_interf.synchronize()
        end_mm.synchronize()
        
        elapsed_time_interf = start_interf.elapsed_time(end_interf)
        elapsed_time_mm = start_mm.elapsed_time(end_mm)

        lats_interf.append(elapsed_time_interf)
        lats_mm.append(elapsed_time_mm)
        print(f"Run {i+1}: {interf_kernel.__class__.__name__} took {elapsed_time_interf:.2f} ms, GEMM took {elapsed_time_mm:.2f} ms")
    
    print(f"P90 latency for {interf_kernel.__class__.__name__} colocated: {np.quantile(lats_interf, 0.9):.2f} ms")
    print(f"P90 latency for GEMM colocated: {np.quantile(lats_mm, 0.9):.2f} ms")
    print("-" * 50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", type=str, required=True, help="Path to the configuration file")
    parser.add_argument("--num_floats", type=int, default=1048576, help="Number of floats to use in the kernel")
    parser.add_argument("--dim", type=int, default=1024, help="Dimension of the kernel")
    parser.add_argument("--num_runs", type=int, default=10, help="Number of runs for each kernel")
    args = parser.parse_args()
    
    # read config
    config = read_config(args.config_file)
    
    # initialize global data
    data = GlobalData(config["init_args"]["shared_lib"], True)

    # update config
    config["init_args"].pop("use_gcontexts")
    config["init_args"]["num_floats"] = args.num_floats
    config["run_args"]["num_floats"] = args.num_floats
    config["init_args"]["idx"] = 1
    config["init_args"]["global_data"] = data
    
    # get stream for the kernel
    stream_mm = torch.cuda.get_stream_from_external(data.get_stream_ptr(0))
    stream_interf = torch.cuda.get_stream_from_external(data.get_stream_ptr(1))
    
    # initialize kernels and data
    interf_kernel = kernel_name_dict[config["kernel_name"]](**config["init_args"])
    mat1, mat2 = alloc_mats(args.dim, args.dim, args.dim)
    
    # run interference kernel alone
    run_interf_kernel_alone(interf_kernel, config["run_args"], stream_interf, args.num_runs)
    
    # run GEMM kernel alone
    run_mm_alone(mat1, mat2, stream_mm, args.num_runs)
    
    # run colocated
    run_colocated(interf_kernel, stream_interf, config["run_args"], mat1, mat2, stream_mm, args.num_runs)
    