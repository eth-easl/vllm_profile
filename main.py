import argparse
import nvtx
import torch
import time

from dotenv import load_dotenv
from vllm import LLM
from vllm.sampling_params import SamplingParams

model_names = {
    "llama": "meta-llama/Llama-3.1-8B",
    "mistral": "mistralai/Ministral-8B-Instruct-2410",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "gemma-9b": "gogole/gemma-2-9b-it",
    "gemma-4b": "google/gemma-3-4b-it",
    "gemma-12b": "google/gemma-3-12b-it",
    "opt-1.3b": "facebook/opt-1.3b"
}

def run_inference(args):
    sampling_params = SamplingParams(max_tokens=args.num_tokens, min_tokens=args.num_tokens)

    assert args.model in model_names, f"Unknown model {args.model}"
    llm = LLM(model=model_names[args.model])
    print("Model initialization completed")

    prompt_tokens = ["Hello" for _ in range(args.prompt_size)]
    prompt = [' '.join(prompt_tokens) for _ in range(args.batch_size)]

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    # Warm-up run
    llm.generate(prompt, sampling_params=sampling_params)
    torch.cuda.synchronize()

    torch.cuda.cudart().cudaProfilerStart()
    for _ in range(1):
        # TODO: check request
        start.record()
        output = llm.generate(prompt, sampling_params=sampling_params)
        end.record()
        torch.cuda.synchronize()
        print(f"Batch took {start.elapsed_time(end)} ms")
    #print([x.outputs for x in output])
    torch.cuda.cudart().cudaProfilerStop()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="opt-1.3b", help="model to run")
    parser.add_argument("--num_tokens", type=int, default=2, help="Number of tokens to generate")
    parser.add_argument("--prompt_size", type=int, default=2, help="Number of tokens in the prompt")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size used for serving")
    args = parser.parse_args()

    # load HF_TOKEN from .env file
    load_dotenv()

    run_inference(args)
