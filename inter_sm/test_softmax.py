
import torch.multiprocessing as mp
import argparse
import json
import os
import copy
import numpy as np

import torch
import threading
from vllm.interference.inter_funcs import kernel_name_dict, GlobalData


def run_softmax(data, barrier, idx):
    print(f"RUN SOFTMAX, ids is {idx}")

    stream = torch.cuda.get_stream_from_external(data.get_stream_ptr(idx))
    logits = torch.rand([16, 128256]).cuda()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    probs = logits.softmax(dim=-1, dtype=torch.float32)
    torch.cuda.synchronize()
    if barrier:
        barrier.wait()

    timings = []
    with torch.cuda.stream(stream):
        for i in range(100000):

            start_event.record()
            probs = logits.softmax(dim=-1, dtype=torch.float32)
            end_event.record()
            stream.synchronize()
            timings.append(start_event.elapsed_time(end_event))

    torch.cuda.synchronize()
    print(f"All iterations done, Median time {np.median(timings)} ms")

def run_inter(args, data, barrier, idx):
    print(f"Start interference kernel, idx {idx}")
    #os.environ['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'] = "50"
    with open(args.interference_config_json, 'r') as f:
        inter_config_dict = json.load(f)

    init_args=inter_config_dict["init_args"]
    run_args=inter_config_dict["run_args"]
    run_args["num_tb"] = args.inter_tb

    init_args["global_data"] = data
    init_args["idx"] = idx

    interference_class=kernel_name_dict[inter_config_dict["kernel_name"]]
    inter_kernel = interference_class(**init_args)
    inter_kernel.run(**run_args)
    torch.cuda.synchronize()

    if barrier:
        barrier.wait()

    print(f"Start kernel, run_args is {run_args}")
    for _ in range(1):
        # if barrier:
        #     barrier.wait()
        inter_kernel.run(**run_args)
    torch.cuda.synchronize()
    print(f"Exiting ....")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interference_config_json", default=None, type=str, help="Interference Config file")
    parser.add_argument("--inter_tb", type=int, default=0, help="Number of thread blocks of the interfering kernel")

    user_args = parser.parse_args()
    with open(user_args.interference_config_json, 'r') as f:
        inter_config_dict = json.load(f)
    init_args=inter_config_dict["init_args"]

    do_interference = user_args.inter_tb > 0

    barrier = threading.Barrier(2) if do_interference else None
    data = GlobalData(init_args['shared_lib'], True)
    threads = []

    threads.append(threading.Thread(target=run_softmax, args=(data,barrier,0,)))

    if do_interference:
        threads.append(threading.Thread(target=run_inter, args=(user_args,data,barrier,1,)))

    for t in threads:
        t.start()

    for t in threads:
        t.join()
