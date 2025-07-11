import multiprocessing.synchronize
from dotenv import load_dotenv

# load HF_TOKEN from .env file
load_dotenv()

import multiprocessing
import os
import json
import time
import torch.multiprocessing as mp
import torch

import arg_utils
import mps_utils
import libgctx.gctx as gctx
import libgctx.interference_kernels as i_kernels

def run_interference(
        path_config: str, num_tb: int, gctx_sm_count_other: int,
        barrier: multiprocessing.synchronize.Barrier = None, 
        shutdown: multiprocessing.synchronize.Event = None,
        max_iters: int = None,
    ):

    gctx_split = gctx.GctxSplit(
       use_gctx=True, 
       sm_count_a=gctx_sm_count_other, 
       init_device=True,
       assert_mps=True,
    )

    gctx_split.set_current_ctx(1)
    gctx_stream = gctx_split.get_stream_ptr(1)
    torch_stream = torch.cuda.get_stream_from_external(gctx_stream)
    torch.cuda.set_stream(torch_stream)
    # Fixme: should not be needed as kernels take stream explicitly

    with open(path_config, 'r') as file_config:
        inter_config_dict = json.load(file_config)
    
    init_args = inter_config_dict["init_args"]
    # init_args["device"] = torch.device('cuda')
    init_args["shared_lib"] = gctx.PATH_LIB

    run_args = inter_config_dict["run_args"]
    init_args["stream"] = gctx_stream

    if num_tb is not None:
        print(f"Overwriting num_tb from args ({num_tb})")
        run_args["num_tb"] = num_tb

    interference_class = i_kernels.kernel_name_dict[inter_config_dict["kernel_name"]]
    inter_kernel = interference_class(**init_args)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    # Warm Up:
    print(f"Performing warmup interference kernel run")
    
    start.record(torch_stream)
    inter_kernel.run(**run_args)
    end.record(torch_stream)
    torch.cuda.synchronize()
    
    print(f"Warmup kernel completed in {round(start.elapsed_time(end), 3)} ms")

    if barrier is not None:
        print(f"Interference arrived at barrier")
        barrier.wait()

    start_i = torch.cuda.Event(enable_timing=True)
    end_i = torch.cuda.Event(enable_timing=True)
    
    start_wall = time.time()

    iteration = 0
    while True:
        
        start_i.record(torch_stream)
        inter_kernel.run(**run_args)
        end_i.record(torch_stream)
        torch.cuda.synchronize()
        
        print(f"Interference kernel {iteration} finished in {round(start_i.elapsed_time(end_i), 3)} ms")
        iteration += 1

        if shutdown is not None and shutdown.is_set():
            print("Shutting down interference due to shutdown signal")
            break
        if max_iters is not None and iteration >= max_iters:
            print(f"Shutting down interference after reaching {max_iters} iterations")
            break 

    torch.cuda.synchronize()
    duration_wall = time.time() - start_wall
    print(f"Completed {iteration} kernel runs in {round(duration_wall):.0f} s (avg per run: {round(duration_wall / iteration):.0f} ms)")
    

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("config", type=str, default=None, help="path of interference config")
    parser.add_argument("--gctx-sm-other", type=int, default=8)
    parser.add_argument("--tb", type=int, default=None, help="number of thread blocks of interference kernel")
    parser.add_argument("--iterations", type=int, default=None, help="number of iterations to run (default: infinite)")


    args = parser.parse_args()

    run_interference(
        path_config=args.config,
        num_tb=args.tb, 
        gctx_sm_count_other=args.gctx_sm_other,
        barrier=mp.Barrier(1), 
        shutdown=None, 
        max_iters=args.iterations,
    )
