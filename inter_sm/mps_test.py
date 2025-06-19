from dotenv import load_dotenv

# load HF_TOKEN from .env file
load_dotenv()

import torch.multiprocessing as mp

import argparse
import torch
import time
import numpy as np
import os
import json

from vllm import LLM
from vllm.sampling_params import SamplingParams
from vllm.inputs import PromptType
from vllm.interference.inter_funcs import CopyKernel, ComputeKernel, kernel_name_dict


model_names = {
    "llama": "/scratch/fstrati/models/hub/models--meta-llama--Llama-3.1-8B/snapshots/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b/", #"meta-llama/Llama-3.1-8B",
    "mistral": "mistralai/Ministral-8B-Instruct-2410",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "gemma-9b": "gogole/gemma-2-9b-it",
    "gemma-4b": "google/gemma-3-4b-it",
    "gemma-12b": "google/gemma-3-12b-it",
    "opt-125m": "facebook/opt-125m"
}

def check_args(args):
    if args.profile:
        assert args.profile in ["full", "prefill", "decode"], "Profile option can be of [full, prefill, decode]"


def run_inference(args, barrier):
    sampling_params = SamplingParams(
        max_tokens=args.num_tokens,
        min_tokens=args.num_tokens,
        seed=42,
        #max_num_batched_tokens=args.batch_size*(args.prompt_size + args.num_tokens),
    )
    assert args.model in model_names, f"Unknown model {args.model}"
    llm = LLM(
        model=model_names[args.model],
        max_num_seqs=args.batch_size,
        max_num_batched_tokens=max(args.batch_size*args.prompt_size, 2048), # TODO
        max_model_len=max(args.batch_size*args.prompt_size, 2048),
        enable_chunked_prefill=False,
        gpu_memory_utilization=0.95,
        profile_prefill=(args.profile=="prefill"),
        profile_decode=(args.profile=="decode"),
        profile_full=(args.profile=="full"),
        profile_step_start=args.num_warmup*(args.num_tokens+1),
        interference_config_json=args.interference_config_json,
        inter_prefill=args.inter_prefill,
        inter_decode=args.inter_decode,
    )
    print("Model initialization completed")

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    profile_external_loop = (args.profile in ["full", "prefill"])
    print(f"profile_external_loop is {profile_external_loop}, PID is {os.getpid()}")

    torch.cuda.synchronize()

    if profile_external_loop:
        torch.cuda.cudart().cudaProfilerStart()

    if barrier:
        barrier.wait()

    for i in range(args.num_warmup+1):
        print(f"Example {i}")
        # generate new inputs every time to avoid prompt caching
        dummy_prompt_token_ids = np.random.randint(10000,
                                               size=(args.batch_size,
                                                     args.prompt_size))
        dummy_prompts: list[PromptType] = [{
            "prompt_token_ids": batch
        } for batch in dummy_prompt_token_ids.tolist()]
        start.record()
        output = llm.generate(dummy_prompts, sampling_params=sampling_params, use_tqdm=False)
        end.record()
        torch.cuda.synchronize()
        print(f"================ Batch {i} took {start.elapsed_time(end)} ms")

    if profile_external_loop:
        torch.cuda.cudart().cudaProfilerStop()


def run_inter(args, barrier):
    os.environ['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'] = str(100-args.mps)
    with open(args.interference_config_json, 'r') as f:
        inter_config_dict = json.load(f)
    init_args=inter_config_dict["init_args"]
    init_args["device"] = torch.device('cuda')
    run_args=inter_config_dict["run_args"]
    run_args["num_tb"] = args.inter_tb

    # only set num_floats if >0
    if args.inter_num_floats > 0:
        run_args["num_floats"] = args.inter_num_floats
        init_args["num_floats"] = args.inter_num_floats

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
    parser.add_argument("--model", type=str, default="llama", help="model to run")
    parser.add_argument("--num_tokens", type=int, default=5, help="Number of tokens to generate")
    parser.add_argument("--prompt_size", type=int, default=1000, help="Number of tokens in the prompt")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size used for serving")
    parser.add_argument("--num_warmup", type=int, default=2, help="Number of warmup steps")
    parser.add_argument("--mps", type=int, default=100, help="MPS percentage for LLM")

    # profiling
    parser.add_argument("--profile", default=None, type=str, help="What to profile (can choose between full, prefill, decode)")

    # interference
    parser.add_argument("--inter_prefill", default=False, action='store_true', help="Launch interference kernel during prefill")
    parser.add_argument("--inter_decode", default=False, action='store_true', help="Launch interference kernel during decode")
    parser.add_argument("--interference_config_json", default=None, type=str, help="Interference Config file")

    parser.add_argument("--inter_tb", type=int, default=0, help="Number of thread blocks of the interfering kernel")
    parser.add_argument("--inter_num_floats", type=int, default=0, help="Number of floats in interference kernel vectors")


    user_args = parser.parse_args()
    check_args(user_args)
    mp.set_start_method('spawn')

    run_inference(user_args, None)

    # do_interference = False
    # if user_args.interference_config_json and user_args.inter_tb > 0:
    #     do_interference = True

    # barrier = mp.Barrier(2) if do_interference else None

    # llm = mp.Process(target=run_inference, args=(user_args, barrier))
    # llm.start()

    # if do_interference:
    #     interf = mp.Process(target=run_inter, args=(user_args, barrier))
    #     interf.start()

    # llm.join()
    # if do_interference:
    #     interf.join()
