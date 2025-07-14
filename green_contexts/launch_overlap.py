import os
import time
import shutil

import arg_utils

def run_llm_wrapper(
        llm_kwargs, 
        position: str, 
        run_barrier, 
        load_barrier, 
        dir_out: str = None, 
        return_val = None,
        repeat_event = None,
    ):

    # unset visible devices to avoid mps issue when ≠ 0
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    from run_llm import run_llm, SyncConfig

    llm_kwargs["sync_config"] = SyncConfig(
        position=position,
        barrier=run_barrier,
        num_invocation=llm_kwargs.get("num_warmup_iterations", 0),
    )

    if position == "prefill":
        llm_kwargs["num_tokens"] = 1
        llm_kwargs["gctx_split_indx"] = 1
        llm_kwargs["add_vllm_kwargs"] = {
            "before_load_barrier": load_barrier,
        }
        if dir_out is not None:
            llm_kwargs["path_step_times"] = os.path.join(dir_out, "prefill.csv")
        if repeat_event is not None:
            llm_kwargs["repeat_until"] = repeat_event
    
    elif position == "decode":
        llm_kwargs["add_vllm_kwargs"] = {
            "after_load_barrier": load_barrier,
        }   
        if dir_out is not None:
            llm_kwargs["path_step_times"] = os.path.join(dir_out, "decode.csv")
        # kwargs["prompt_size"] = 4096
    else:
        raise ValueError(f"Position {position} is not recognized")
    
    (ttft, tpot) = run_llm(**llm_kwargs)

    if repeat_event is not None and position == "decode":
        repeat_event.set()

    if return_val is not None:
        if position == "prefill":
            return_val.value = ttft
        else:
            return_val.value = tpot
    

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

    parser.add_argument("-o", "--dir-out", type=str, default=None, help=f"base dir for output")
    parser.add_argument("--overwrite", action="store_true", help="overwrite existing data in the given base dir")
    parser.add_argument("--gctx-sm", type=int, default=None)
    parser.add_argument("--split", action="store_true", help="Run both request sequentially instead of concurrently")
    args = parser.parse_args()

    arg_utils.apply_vllm_verbose(args)

    import torch
    import torch.multiprocessing as mp
    
    # Set start method to 'spawn' to ensure clean CUDA context in each process
    # necessary when using MPS (Multi-Process Service)
    mp.set_start_method('spawn')

    mode = "split" if args.split else "overlap"

    base_dir_out = args.dir_out
    sub_dir_out = None

    if base_dir_out is not None:
        sub_dir_out = os.path.join(base_dir_out, mode)

        if os.path.exists(sub_dir_out):
            if args.overwrite:
                shutil.rmtree(sub_dir_out)
            else:
                raise ValueError(f"Directory {sub_dir_out} already exists and '--overwrite' is not set")

        arg_utils.write_all_settings(os.path.join(sub_dir_out, "settings.csv"), args)

    kwargs_llm = {
        "model": args.model,
        "num_tokens": args.num_tokens,
        "batch_size": args.batch_size,
        "prompt_size": args.prompt_size,
        "num_warmup_iterations": args.num_warmup,
        "gctx_sm_count": args.gctx_sm,
    }

    if args.hf_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    barrier_parties = 1 if args.split else 2

    run_barrier = mp.Barrier(barrier_parties) 
    load_barrier = mp.Barrier(barrier_parties)

    repeat_event = None if args.split else mp.Event()

    ttft_prefill = mp.Value('d', 0.0)
    tpot_decode = mp.Value('d', 0.0)
    
    proc_decode = mp.Process(target=run_llm_wrapper, kwargs={
        "llm_kwargs": kwargs_llm,
        "position": "decode",
        "run_barrier": run_barrier,
        "load_barrier": load_barrier,
        "dir_out": sub_dir_out,
        "return_val": tpot_decode,
        "repeat_event": repeat_event,
    })

    proc_prefill = mp.Process(target=run_llm_wrapper, kwargs={
        "llm_kwargs": kwargs_llm,
        "position": "prefill",
        "run_barrier": run_barrier,
        "load_barrier": load_barrier,
        "dir_out": sub_dir_out,
        "return_val": ttft_prefill,
        "repeat_event": repeat_event,
    })

    if args.split:
        proc_decode.start()
        proc_decode.join()
        proc_prefill.start()
        proc_prefill.join()
    
    else:
        proc_decode.start()
        proc_prefill.start()

        for proc in [proc_decode, proc_prefill]:
            proc.join()

    if base_dir_out is not None:

        os.makedirs(base_dir_out, exist_ok=True)
        path_summary = os.path.join(base_dir_out, "summary.csv")

        write_header = not os.path.isfile(path_summary)

        with open(path_summary, 'a') as file_out:

            if write_header:
                file_out.write("mode,type,value\n")

            arg_utils.write_csv(file_out, [
                mode, "prefill-ttft", round(ttft_prefill.value, 3)
            ])

            arg_utils.write_csv(file_out, [
                mode, "decode-tpot", round(tpot_decode.value, 3)
            ])
