from dotenv import load_dotenv
import os

# load HF_TOKEN from .env file
load_dotenv()

import arg_utils

if __name__ == "__main__":

    parser = arg_utils.create_inference_parser()
    parser.add_argument("-o", "--path-out", type=str, default=None, help=f"path for step timings")
    parser.add_argument("--gctx-sm", type=int, default=None)
    args = parser.parse_args()

    has_interference = arg_utils.has_interference(args)
    import torch.multiprocessing as mp

    barrier = mp.Barrier(2) if has_interference else None

    kwargs_llm = {
        "model": args.model,
        "num_tokens": args.num_tokens,
        "batch_size": args.batch_size,
        "prompt_size": args.prompt_size,
        "num_warmup_iterations": args.num_warmup,
        "path_step_times": args.path_out,
        "barrier": barrier,
        "gctx_sm_count": args.gctx_sm,
    }

    if args.hf_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    
    from run_interference import run_interference
    from run_llm import run_llm

    proc_llm = mp.Process(target=run_llm, kwargs=kwargs_llm)
    proc_llm.start()

    if has_interference:
        shutdown_event = mp.Event()
        kwargs_interference = {
            "path_config": args.interference_config,
            "num_tb": args.interference_tb,
            "barrier": barrier,
            "shutdown": shutdown_event,
            "gctx_sm_count_other": args.gctx_sm,
        }
        proc_interference = mp.Process(target=run_interference, kwargs=kwargs_interference)
        proc_interference.start()

    proc_llm.join()

    if has_interference:
        shutdown_event.set()
        print("Waiting for interference kernel to finish")
        # TODO: maybe simply kill instead?
        proc_interference.join()

