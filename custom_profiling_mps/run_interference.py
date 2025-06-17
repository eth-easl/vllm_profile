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

def run_interference(
        path_config: str, num_tb: int, 
        barrier: multiprocessing.synchronize.Barrier = None, 
        shutdown: multiprocessing.synchronize.Event = None,
        mps_perc: int = None,
    ):

    if mps_perc is not None:
        os.environ['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'] = str(mps_perc)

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
    
    num_runs = 1
    start_wall = time.time()

    while (shutdown is None) or (not shutdown.is_set()):
        start_i.record()
        inter_kernel.run(**run_args)
        end_i.record()
        torch.cuda.synchronize()
        print(f"Interference kernel {num_runs} finished in {round(start_i.elapsed_time(end_i), 3)} ms")
        num_runs += 1

    torch.cuda.synchronize()
    duration_wall = time.time() - start_wall
    print(f"Completed {num_runs} kernel runs in {round(duration_wall/1000):.0f} s (avg per run: {round(duration_wall / num_runs):.0f} ms)")
    

if __name__ == "__main__":
    run_interference(
        path_config=os.path.join(os.path.dirname(__file__), "kernel_configs", "compute_kernel_config.json"),
        num_tb=132, barrier=mp.Barrier(1), shutdown=None, mps_perc=10,
    )