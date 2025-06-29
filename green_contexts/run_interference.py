import multiprocessing.synchronize
from dotenv import load_dotenv

# load HF_TOKEN from .env file
load_dotenv()

import torch
import multiprocessing
import os
import json
import time
import torch.multiprocessing as mp

import arg_utils
import mps_utils

def run_interference(
        path_config: str, num_tb: int, 
        barrier: multiprocessing.synchronize.Barrier = None, 
        shutdown: multiprocessing.synchronize.Event = None,
        max_iters: int = None,
        mps_perc: int = None,
    ):

    if mps_perc is not None:
        mps_utils.set_mps_perc(mps_perc)


    from vllm.interference.inter_funcs import kernel_name_dict
    torch.cuda.init()

    with open(path_config, 'r') as file_config:
        inter_config_dict = json.load(file_config)
    
    init_args=inter_config_dict["init_args"]
    init_args["device"] = torch.device('cuda')
    run_args=inter_config_dict["run_args"]

    if num_tb is not None:
        print(f"Overwriting num_tb from args ({num_tb})")
        run_args["num_tb"] = num_tb

    interference_class=kernel_name_dict[inter_config_dict["kernel_name"]]
    inter_kernel = interference_class(**init_args)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    # Warm Up:
    print(f"Performing warmup interference kernel run")
    
    start.record()
    inter_kernel.run(**run_args)
    end.record()
    torch.cuda.synchronize()
    
    print(f"Warmup kernel completed in {round(start.elapsed_time(end), 3)} ms")

    if barrier is not None:
        barrier.wait()

    start_i = torch.cuda.Event(enable_timing=True)
    end_i = torch.cuda.Event(enable_timing=True)
    
    start_wall = time.time()

    iteration = 0
    while True:
        
        start_i.record()
        inter_kernel.run(**run_args)
        end_i.record()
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

    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, default=None, help="path of interference config")
    parser.add_argument("--tb", type=int, default=None, help="number of thread blocks of interference kernel")
    parser.add_argument("--iterations", type=int, default=None, help="number of iterations to run (default: infinite)")
    parser.add_argument("--mps-perc", type=int, default=None)

    args = parser.parse_args()

    try:
        if args.mps_perc is not None:
            mps_utils.start_mps()
        
        run_interference(
            path_config=args.config,
            num_tb=args.tb, 
            barrier=mp.Barrier(1), 
            shutdown=None, 
            max_iters=args.iterations,
            mps_perc=args.mps_perc,
        )
    finally:
        if args.mps_perc is not None:
            mps_utils.stop_mps()