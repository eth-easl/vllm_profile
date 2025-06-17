
import torch.multiprocessing as mp
import argparse
import json
import os
import copy

import torch
from vllm.interference.inter_funcs import kernel_name_dict, GlobalData


def run_softmax(args, barrier):
    print(f"RUN SOFTMAX")
    os.environ['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'] = "50"

    logits = torch.rand([16, 128256]).cuda()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    total_start_event = torch.cuda.Event(enable_timing=True)
    total_end_event = torch.cuda.Event(enable_timing=True)

    if barrier:
        barrier.wait()
    #torch.cuda.cudart().cudaProfilerStart()

    for i in range(100):
        if i==3:
            total_start_event.record()
        start_event.record()
        probs = logits.softmax(dim=-1, dtype=torch.float32)
        end_event.record()
        torch.cuda.synchronize()
        print(f"Step {i} took {start_event.elapsed_time(end_event)} ms")
    #torch.cuda.cudart().cudaProfilerStop()
    total_end_event.record()
    torch.cuda.synchronize()
    print(f"All iterations took {total_start_event.elapsed_time(total_end_event)} ms")

def run_inter(args, barrier, idx):
    print(f"Start  interference kernel!")
    #os.environ['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'] = "50"
    with open(args.interference_config_json, 'r') as f:
        inter_config_dict = json.load(f)

    init_args=inter_config_dict["init_args"]
    run_args=inter_config_dict["run_args"]
    run_args["num_tb"] = args.inter_tb

    data = GlobalData(init_args['shared_lib'], True)
    init_args["global_data"] = data
    init_args["idx"] = idx

    interference_class=kernel_name_dict[inter_config_dict["kernel_name"]]
    inter_kernel = interference_class(**init_args)
    inter_kernel.run(**run_args)

    if barrier:
        barrier.wait()

    print(f"Start kernel, run_args is {run_args}")
    for _ in range(10):
        if barrier:
            barrier.wait()
    inter_kernel.run(**run_args)
    torch.cuda.synchronize()
    print(f"Exiting ....")

def run_inter_streams(args):
    with open(args.interference_config_json, 'r') as f:
        inter_config_dict = json.load(f)

    interference_class=kernel_name_dict[inter_config_dict["kernel_name"]]
    init_args=inter_config_dict["init_args"]
    run_args=inter_config_dict["run_args"]
    run_args["num_tb"] = args.inter_tb

    data = GlobalData(init_args['shared_lib'], True)

    init_args0 = copy.deepcopy(init_args)
    init_args0["idx"] = 0
    init_args0["global_data"] = data

    init_args1 = copy.deepcopy(init_args)
    init_args1["idx"] = 1
    init_args1["global_data"] = data

    kernel0 = interference_class(**init_args0)
    kernel0.run(**run_args)

    kernel1 = interference_class(**init_args1)
    kernel1.run(**run_args)

    for _ in range(10):
        kernel0.run(**run_args)
        kernel1.run(**run_args)
    torch.cuda.synchronize()
    print(f"Exiting ....")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interference_config_json", default=None, type=str, help="Interference Config file")
    parser.add_argument("--inter_tb", type=int, default=0, help="Number of thread blocks of the interfering kernel")

    user_args = parser.parse_args()
    mp.set_start_method('spawn')
    run_inter_streams(user_args)

    # do_interference = False
    # if user_args.interference_config_json and user_args.inter_tb > 0:
    #     do_interference = True

    # barrier = mp.Barrier(1) if do_interference else None

    # if do_interference:
    #     interf = mp.Process(target=run_inter, args=(user_args, barrier, 0))
    #     interf.start()

    # # softmax = mp.Process(target=run_inter, args=(user_args, barrier, 1))
    # # softmax.start()
    # # softmax.join()
    # if do_interference:
    #     interf.join()