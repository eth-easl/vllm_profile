import argparse
import torch
import time
import numpy as np

from dotenv import load_dotenv

from vllm import LLM
from vllm.sampling_params import SamplingParams
from vllm.inputs import PromptType


model_names = {
    "llama": "meta-llama/Llama-3.1-8B",
    "mistral": "mistralai/Ministral-8B-Instruct-2410",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "gemma-9b": "gogole/gemma-2-9b-it",
    "gemma-4b": "google/gemma-3-4b-it",
    "gemma-12b": "google/gemma-3-12b-it",
    "opt-1.3b": "facebook/opt-1.3b"
}

def check_args(args):
    if args.profile:
        assert args.profile in ["full", "prefill", "decode"], "Profile option can be of [full, prefill, decode]"
        if args.profile == "prefill":
            assert args.num_tokens==1, "For prefill-only profiling, give num_tokens=1"


def run_inference(args):
    sampling_params = SamplingParams(max_tokens=args.num_tokens, min_tokens=args.num_tokens, seed=42)

    assert args.model in model_names, f"Unknown model {args.model}"
    llm = LLM(model=model_names[args.model])
    print("Model initialization completed")

    dummy_prompt_token_ids = np.random.randint(10000,
                                               size=(args.batch_size,
                                                     args.prompt_size))
    dummy_prompts: list[PromptType] = [{
        "prompt_token_ids": batch
    } for batch in dummy_prompt_token_ids.tolist()]

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    profile_external_loop = (args.profile in ["full", "prefill"])
    profile_token = (args.profile == "decode")

    # Warm-up run
    llm.generate(dummy_prompts, sampling_params=sampling_params)
    torch.cuda.synchronize()

    if profile_external_loop:
        torch.cuda.cudart().cudaProfilerStart()
    for _ in range(1):
        # TODO: check request
        start.record()
        output = llm.generate(dummy_prompts, sampling_params=sampling_params)
        end.record()
        torch.cuda.synchronize()
        print(f"Batch took {start.elapsed_time(end)} ms")
    #print([x.outputs for x in output])
    if profile_external_loop:
        torch.cuda.cudart().cudaProfilerStop()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="opt-1.3b", help="model to run")
    parser.add_argument("--num_tokens", type=int, default=2, help="Number of tokens to generate")
    parser.add_argument("--prompt_size", type=int, default=1000, help="Number of tokens in the prompt")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size used for serving")

    parser.add_argument("--profile", default=None, type=str, help="What to profile (can choose between full, prefill, decode)")

    args = parser.parse_args()

    # load HF_TOKEN from .env file
    load_dotenv()

    check_args(args)
    run_inference(args)
