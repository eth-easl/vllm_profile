from dotenv import load_dotenv
from vllm.interference.inter_funcs import  kernel_name_dict


# load HF_TOKEN from .env file
load_dotenv()

import torch.multiprocessing as mp

import argparse
import torch
import time
import numpy as np
import os
import json

def run_inter(args):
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

    print(f"Start kernel, run_args is {run_args}")
    inter_kernel.run(**run_args)
    print(f"Exiting....")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--interference_config_json", default=None, type=str, help="Interference Config file")

    parser.add_argument("--inter_tb", type=int, default=0, help="Number of thread blocks of the interfering kernel")


    user_args = parser.parse_args()
    run_inter(user_args)

    # mp.set_start_method('spawn')

    # interf = mp.Process(target=run_inter, args=(user_args,))
    # interf.start()
    # interf.join()
