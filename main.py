from dotenv import load_dotenv

# load HF_TOKEN from .env file
load_dotenv()

import argparse
import torch
import numpy as np
import torch.multiprocessing as mp
import json


from vllm import LLM
from vllm.sampling_params import SamplingParams
from vllm.inputs import PromptType


model_names = {
    "llama": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "mistral": "mistralai/Ministral-8B-Instruct-2410",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "gemma-1b": "google/gemma-3-1b-it",
    "gemma-9b": "gogole/gemma-2-9b-it",
    "gemma-4b": "google/gemma-3-4b-it",
    "gemma-12b": "google/gemma-3-12b-it",
    "opt-1.3b": "facebook/opt-1.3b"
}

def check_args(args):
    if args.profile:
        assert args.profile in ["full", "prefill", "decode"], "Profile option can be of [full, prefill, decode]"
        if args.v0 and args.profile == "prefill":
            assert args.num_tokens==1, "For prefill-only profiling with v0, give num_tokens=1"


def run_inference(args):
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
        gpu_memory_utilization=0.9,
        profile_prefill=(args.profile=="prefill") and (not args.v0),
        profile_decode=(args.profile=="decode") and (not args.v0),
        profile_full=(args.profile=="full") and (not args.v0),
        profile_step_start=args.num_warmup*(args.num_tokens+1),
        interference_config_json=args.interference_config_json,
        inter_prefill=args.inter_prefill,
        inter_decode=args.inter_decode,
    )
    print("Model initialization completed")

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    profile_external_loop = args.profile in ["full", "prefill"]
    print(f"profile_external_loop is {profile_external_loop}")

    torch.cuda.synchronize()

    if profile_external_loop:
        torch.cuda.cudart().cudaProfilerStart()

    for i in range(args.num_warmup+1):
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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="llama", help="model to run")
    parser.add_argument("--num_tokens", type=int, default=5, help="Number of tokens to generate")
    parser.add_argument("--prompt_size", type=int, default=1000, help="Number of tokens in the prompt")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size used for serving")
    parser.add_argument("--num_warmup", type=int, default=2, help="Number of warmup steps")

    # profiling
    parser.add_argument("--profile", default=None, type=str, help="What to profile (can choose between full, prefill, decode)")
    parser.add_argument('--v0', default=False,
                        action='store_true', help="True if running in a machine where v0 engine is used") # TODO: discover automatically

    # interference
    parser.add_argument("--inter_prefill", default=False, action='store_true', help="Launch interference kernel during prefill")
    parser.add_argument("--inter_decode", default=False, action='store_true', help="Launch interference kernel during decode")
    parser.add_argument("--interference_config_json", default=None, type=str, help="Interference Config file")

    # kernenl launch args
    parser.add_argument("--num_tb", type=int, default=None, help="Number of threadblocks to launch for interference kernel")
    parser.add_argument("--num_threads_per_block", type=int, default=None, help="Number of threads per block for interference kernel")

    args = parser.parse_args()

    check_args(args)
    mp.set_start_method('spawn')

    # overrirde interference kernel launch config
    if args.interference_config_json is not None:
        with open(args.interference_config_json, 'r') as f:
            inter_config = json.load(f)

        inter_config["num_requests"] = args.num_warmup + 1  # warmup + 1 actual run
        if args.num_tb is not None:
            inter_config["run_args"]["num_tb"] = args.num_tb
        if args.num_threads_per_block is not None:
            inter_config["run_args"]["num_threads_per_block"] = args.num_threads_per_block
        
        with open(args.interference_config_json, 'w') as f:
            json.dump(inter_config, f, indent=2)

    run_inference(args)
