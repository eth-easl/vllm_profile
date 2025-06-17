from dotenv import load_dotenv

# load HF_TOKEN from .env file
load_dotenv()

import torch.multiprocessing as mp
import os

import arg_utils
from run_interference import run_interference
from run_llm import run_llm

if __name__ == "__main__":

    parser = arg_utils.create_inference_parser()
    parser.add_argument("-o", "--path-out", type=str, default=None, help=f"path for step timings")
    parser.add_argument("--mps-llm", type=int, default=None)
    parser.add_argument("--mps-interference", type=int, default=None)
    args = parser.parse_args()

    has_interference = arg_utils.has_interference(args)

    barrier = mp.Barrier(2) if has_interference else None

    kwargs_llm = {
        "model": args.model,
        "num_tokens": args.num_tokens,
        "batch_size": args.batch_size,
        "prompt_size": args.prompt_size,
        "num_warmup_iterations": args.num_warmup,
        "path_step_times": args.path_out,
        "barrier": barrier,
        "mps_perc": args.mps_llm,
    }

    if args.hf_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    proc_llm = mp.Process(target=run_llm, kwargs=kwargs_llm)
    proc_llm.start()

    if has_interference:
        shutdown_event = mp.Event()
        kwargs_interference = {
            "path_config": args.interference_config,
            "num_tb": args.interference_tb,
            "barrier": barrier,
            "shutdown": shutdown_event,
            "mps_perc": args.mps_interference,
        }
        proc_interference = mp.Process(target=run_interference, kwargs=kwargs_interference)
        proc_interference.start()

    proc_llm.join()

    if has_interference:
        shutdown_event.set()
        print("Waiting for interference kernel to finish")
        # TODO: maybe simply kill instead?
        proc_interference.join()

