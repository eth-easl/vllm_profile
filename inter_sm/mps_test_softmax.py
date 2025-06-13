
import torch.multiprocessing as mp
import argparse
import json
import os

import torch
from vllm.interference.inter_funcs import kernel_name_dict


def run_softmax(args, barrier):
    print(f"RUN SOFTMAX")
    os.environ['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'] = "50"

    logits = torch.rand([16, 128256]).cuda()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    if barrier:
        barrier.wait()
    #torch.cuda.cudart().cudaProfilerStart()
    for i in range(100):
        start_event.record()
        probs = logits.softmax(dim=-1, dtype=torch.float32)
        end_event.record()
        torch.cuda.synchronize()
        print(f"Step {i} took {start_event.elapsed_time(end_event)} ms")
    #torch.cuda.cudart().cudaProfilerStop()
    torch.cuda.synchronize()
    print(f"EXIT")

def run_inter(args, barrier):
    os.environ['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'] = "50"
    with open(args.interference_config_json, 'r') as f:
        inter_config_dict = json.load(f)
    init_args=inter_config_dict["init_args"]
    init_args["device"] = torch.device('cuda')
    run_args=inter_config_dict["run_args"]
    run_args["num_tb"] = args.inter_tb

    # TODO
    interference_class=kernel_name_dict[inter_config_dict["kernel_name"]]
    inter_kernel = interference_class(**init_args)
    inter_kernel.run(**run_args)

    barrier.wait()

    print(f"Start kernel, run_args is {run_args}")
    inter_kernel.run(**run_args)
    print(f"Exiting....")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interference_config_json", default=None, type=str, help="Interference Config file")
    parser.add_argument("--inter_tb", type=int, default=0, help="Number of thread blocks of the interfering kernel")

    user_args = parser.parse_args()
    mp.set_start_method('spawn')

    do_interference = False
    if user_args.interference_config_json and user_args.inter_tb > 0:
        do_interference = True

    barrier = mp.Barrier(2) if do_interference else None

    softmax = mp.Process(target=run_softmax, args=(user_args, barrier))
    softmax.start()

    if do_interference:
        interf = mp.Process(target=run_inter, args=(user_args, barrier))
        interf.start()

    softmax.join()
    if do_interference:
        interf.join()