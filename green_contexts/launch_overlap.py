import os
import time

import arg_utils

def run_llm_wrapper(kwargs, position: str, run_barrier, load_barrier):

    # unset visible devices to avoid mps issue when ≠ 0
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    from run_llm import run_llm, SyncConfig

    kwargs["sync_config"] = SyncConfig(
        position=position,
        barrier=run_barrier,
        num_invocation=kwargs.get("num_warmup_iterations", 0),
    )

    if position == "prefill":
        kwargs["num_tokens"] = 1
        kwargs["prompt_size"] = 4096
        kwargs["gctx_split_indx"] = 1
        kwargs["add_vllm_kwargs"] = {
            "before_load_barrier": load_barrier,
        }
    else:
        kwargs["add_vllm_kwargs"] = {
            "after_load_barrier": load_barrier,
        }
    
    run_llm(**kwargs)
    
def check_process_success(processes: list):
    
    try:
        while any(proc.is_alive() for proc in processes):
            for proc in filter(lambda p: not p.is_alive(), processes):
                proc.join()
                if proc.exitcode != 0:
                    print(f"Process {proc.name} exited with code {proc.exitcode}")
                    for other_proc in processes:
                        if other_proc.is_alive():
                            other_proc.kill()
                            other_proc.join()
                    exit(proc.exitcode)
            
            time.sleep(.1)
        
        for proc in processes:
            proc.join()
                
    except KeyboardInterrupt:
        for proc in processes:
            if proc.is_alive():
                proc.kill()
                proc.join()
        exit(1)

if __name__ == "__main__":
    
    parser = arg_utils.create_llm_parser()

    parser.add_argument("-o", "--path-out", type=str, default=None, help=f"path for step timings")
    parser.add_argument("--gctx-sm", type=int, default=None)
    parser.add_argument("--overlap", action="store_true", help="Overlap a prefill request over decode")
    args = parser.parse_args()
    arg_utils.apply_vllm_verbose(args)

    import torch
    import torch.multiprocessing as mp
    
    print(torch.cuda.device_count())
    
    # Set start method to 'spawn' to ensure clean CUDA context in each process
    # necessary when using MPS (Multi-Process Service)
    mp.set_start_method('spawn')

    kwargs_llm = {
        "model": args.model,
        "num_tokens": args.num_tokens,
        "batch_size": args.batch_size,
        "prompt_size": args.prompt_size,
        "num_warmup_iterations": args.num_warmup,
        "path_step_times": args.path_out,
        "gctx_sm_count": args.gctx_sm,
    }

    if args.hf_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    # sync_config_decode = SyncConfig(
    #     position="decode",
    #     barrier=barrier,
    #     num_invocation=args.num_warmup
    # )
    # sync_config_prefill = SyncConfig(
    #     position="prefill",
    #     barrier=barrier,
    #     num_invocation=args.num_warmup
    # )
    
    # kwargs_decode = kwargs_llm.copy()
    # kwargs_decode["sync_config"] = sync_config_decode
    # kwargs_prefill = kwargs_llm.copy()
    # kwargs_prefill["sync_config"] = sync_config_prefill
    # kwargs_prefill["num_tokens"] = 1

    barrier_parties = 2 if args.overlap else 1

    run_barrier = mp.Barrier(barrier_parties) 
    load_barrier = mp.Barrier(barrier_parties)
    
    proc_decode = mp.Process(target=run_llm_wrapper, args=[kwargs_llm, "decode", run_barrier, load_barrier])
    proc_decode.start()
    procs = [proc_decode]

    if args.overlap:
        proc_prefill = mp.Process(target=run_llm_wrapper, args=[kwargs_llm, "prefill", run_barrier, load_barrier])
        proc_prefill.start()
        procs.append(proc_prefill)

    for proc in procs:
        proc.join()
    