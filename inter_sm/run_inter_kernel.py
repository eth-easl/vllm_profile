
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


def run_inter(inter_config_dict, args, data, idx):
    print(f"Start interference kernel, idx {idx}")

    init_args=inter_config_dict["init_args"]
    run_args=inter_config_dict["run_args"]

    init_args["global_data"] = data
    init_args["idx"] = idx
    init_args["num_floats"] = args.inter_num_floats
    init_args.pop("use_gcontexts")

    run_args["num_tb"] = args.inter_tb
    run_args["num_floats"] = args.inter_num_floats


    interference_class=kernel_name_dict[inter_config_dict["kernel_name"]]
    inter_kernel = interference_class(**init_args)
    inter_kernel.run(**run_args)
    torch.cuda.synchronize()


    # print(f"Start kernel, run_args is {run_args}")
    # for _ in range(10):
    #     start = time.time()
    #     inter_kernel.run(**run_args)
    #     torch.cuda.synchronize()
    #     print(f"total time is {(time.time()-start)*1000} ms")
    # torch.cuda.synchronize()
    print(f"Exiting ....")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interference_config_json", default=None, type=str, help="Interference Config file")
    parser.add_argument("--inter_tb", type=int, default=0, help="Number of thread blocks of the interfering kernel")
    parser.add_argument("--inter_num_floats", type=int, default=0, help="Number of floats in the interference kernel's arrays")

    user_args = parser.parse_args()
    with open(user_args.interference_config_json, 'r') as f:
        inter_config_dict = json.load(f)
    init_args=inter_config_dict["init_args"]

    data = GlobalData(init_args['shared_lib'], True)
    run_inter(inter_config_dict, user_args,data,1)
