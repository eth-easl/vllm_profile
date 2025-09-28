
# script to run interference kernel alone, used for profiling

import time
import torch.multiprocessing as mp
import argparse
import json
import os
import copy
import numpy as np

import torch
import threading
from vllm.interference.inter_funcs import kernel_name_dict, GlobalData


def run_inter(inter_config_dict, data, idx, barrier):
    print(f"Start interference kernel, idx {idx}")

    init_args=inter_config_dict["init_args"]
    run_args=inter_config_dict["run_args"]

    init_args["global_data"] = data
    init_args["idx"] = idx
    init_args.pop("use_gcontexts")

    interference_class=kernel_name_dict[inter_config_dict["kernel_name"]]
    inter_kernel = interference_class(**init_args)
    inter_kernel.run(**run_args)
    torch.cuda.synchronize()
    barrier.wait()

    print(f"Start kernel, run_args is {run_args}")
    for _ in range(10):
        if barrier:
            barrier.wait()
        start = time.time()
        inter_kernel.run(**run_args)
        torch.cuda.synchronize()
        print(f"Thread {idx}, total time is {(time.time()-start)*1000} ms")
    torch.cuda.synchronize()
    print(f"Exiting ....")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config0", default=None, type=str, help="Interference Config file 0")
    parser.add_argument("--config1", default=None, type=str, help="Interference Config file 0")

    user_args = parser.parse_args()
    inter_configs = [None, None]
    with open(user_args.config0, 'r') as f:
        inter_configs[0] = json.load(f)
    num_threads=1

    if user_args.config1:
        with open(user_args.config1, 'r') as f:
            inter_configs[1]= json.load(f)
        num_threads=2
    init_args=inter_configs[0]["init_args"]

    data = GlobalData(init_args['shared_lib'], True)
    threads = []
    barrier = threading.Barrier(num_threads)
    for i in range(num_threads):
        thread = threading.Thread(target = run_inter, args = (inter_configs[i], data, i, barrier))
        threads.append(thread)

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()
