import multiprocessing.synchronize
from dotenv import load_dotenv

# load HF_TOKEN from .env file
load_dotenv()

import multiprocessing
import numpy as np
from multiprocessing import Queue
import os

from vllm import LLM, SamplingParams
from vllm.inputs import PromptType
import torch
import libgctx.gctx as gctx

model_names = {
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "llama-70b": "meta-llama/Llama-3.3-70B-Instruct",
    "mistral": "mistralai/Ministral-8B-Instruct-2410",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "qwen-32b": "Qwen/Qwen3-32B",
    "qwen-14b": "Qwen/Qwen3-14B",
    "gemma-1b": "google/gemma-3-1b-it",
    "gemma-9b": "gogole/gemma-2-9b-it",
    "gemma-4b": "google/gemma-3-4b-it",
    "gemma-12b": "google/gemma-3-12b-it",
    "opt-1.3b": "facebook/opt-1.3b"
}

def get_dummy_prompts(batch_size: int, prompt_size: int):

    dummy_prompt_token_ids = np.random.randint(
        10000, size=(batch_size, prompt_size)
    )
    dummy_prompts: list[PromptType] = [{
        "prompt_token_ids": batch
    } for batch in dummy_prompt_token_ids.tolist()]

    return dummy_prompts

def handle_queue(queue: Queue, out_path: str):

    """
    - if queue is not `None` and no path given: clear queue
    - if queue is not `None` and path given: write out queue contents to 
    - no effect if queue is `None`
    """

    if queue is not None:

        try:
            if out_path is not None:
                os.makedirs(os.path.dirname(out_path), exist_ok=True)

                with open(out_path, 'w') as file_out:
                    file_out.write(f"step_global,step_batch,time_ms\n")
                    step_offset = None
                    
                    while (entry := queue.get(timeout=5)) != -1:

                        if step_offset is None:
                            step_offset = entry[0]
                        file_out.write(f"{entry[0]},{entry[0] - step_offset},{entry[1]}\n")
                
                print(f"Wrote step times to {out_path}")
        
            else:
                while queue.get(timeout=5) != -1:
                    _ = queue.get()

        except TimeoutError as e:
            print(f"WARNING: Queue did not contain end symbol (-1)")

def run_iteration(
        i: int,
        llm, 
        sampling_params, 
        batch_size: int, 
        prompt_size: int,
        step_time_queue: Queue = None,
        step_time_out_path: str = None,
    ):

    llm: LLM = llm # for type annotations 

    print(f"Starting Batch {i}")

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()

    dummy_prompts = get_dummy_prompts(batch_size, prompt_size)

    start.record()
    output = llm.generate(dummy_prompts, sampling_params=sampling_params, use_tqdm=False)
    end.record()
    torch.cuda.synchronize()

    handle_queue(step_time_queue, step_time_out_path)
    
    print(f"Batch {i} took {start.elapsed_time(end)} ms")


def run_llm(
        model: str,
        num_tokens: int,
        batch_size: int,
        prompt_size: int,
        num_warmup_iterations: int = 0,
        path_step_times: str = None,
        barrier: multiprocessing.synchronize.Barrier = None,
        gctx_sm_count: int = None,
    ):

    sampling_params = SamplingParams(
        max_tokens=num_tokens,
        min_tokens=num_tokens,
        seed=42,
        #max_num_batched_tokens=args.batch_size*(args.prompt_size + args.num_tokens),
    )

    step_time_queue = Queue()

    gctx_config = {
        "path_python": gctx.PATH_PYTHON,
        "sm_count": gctx_sm_count
    } if gctx_sm_count is not None else None

    assert model in model_names, f"Unknown model {model}"
    
    llm = LLM(
        model=model_names[model],
        max_num_seqs=batch_size,
        max_num_batched_tokens=max(batch_size*prompt_size, 2048), # TODO
        max_model_len=max(batch_size*prompt_size, 2048),
        enable_chunked_prefill=False,
        gpu_memory_utilization=0.8,
        dtype="bfloat16",
        step_time_queue=step_time_queue,
        gctx_config=gctx_config,
    )
    
    print("Model initialization completed")

    torch.cuda.synchronize()

    if barrier is not None:
        print(f"LLM arrived at barrier")
        barrier.wait()

    for i in range(num_warmup_iterations):
        run_iteration(
            i=f"w{i+1}", llm=llm, sampling_params=sampling_params, 
            batch_size=batch_size, prompt_size=prompt_size,
            step_time_queue=step_time_queue, step_time_out_path=None,
        )

    run_iteration(
        i="r1", llm=llm, sampling_params=sampling_params, 
        batch_size=batch_size, prompt_size=prompt_size,
        step_time_queue=step_time_queue, step_time_out_path=path_step_times,
    )
