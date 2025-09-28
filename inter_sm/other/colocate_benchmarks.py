import argparse
import json
import numpy as np
import torch

from vllm.interference.inter_funcs import kernel_name_dict, GlobalData

def read_config(config_file):
    with open(config_file, 'r') as f:
        config_dict = json.load(f)
    return config_dict

def run_alone(kernel, run_args, stream, num_runs, k_idx):
    print(f"Running {kernel.__class__.__name__} {k_idx} alone for {num_runs} runs")
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    
    lats = []
    for i in range(num_runs):
        start.record(stream)
        kernel.run(**run_args)
        end.record(stream)
        # Synchronize the specific stream instead of all streams
        stream.synchronize()

        elapsed_time = start.elapsed_time(end)
        lats.append(elapsed_time)
        print(f"Run {i+1}: {elapsed_time:.2f} ms")

    print(f"P90 latency for {kernel.__class__.__name__} {k_idx} alone: {np.quantile(lats, 0.9):.2f} ms")
    print("-" * 50)


def run_colocated(
    kernel_a,
    kernel_b,
    run_args_a,
    run_args_b,
    stream_a,
    stream_b,
    num_runs
):
    print(f"Running {kernel_a.__class__.__name__} 1 and {kernel_b.__class__.__name__} 2 colocated for {num_runs} runs")
    start_a = torch.cuda.Event(enable_timing=True)
    end_a = torch.cuda.Event(enable_timing=True)
    start_b = torch.cuda.Event(enable_timing=True)
    end_b = torch.cuda.Event(enable_timing=True)
    
    lats_a = []
    lats_b = []
    for i in range(num_runs):
        # launch interf kernel first
        start_a.record(stream_a)
        kernel_a.run(**run_args_a)
        end_a.record(stream_a)

        # start workload kernel second
        start_b.record(stream_b)
        kernel_b.run(**run_args_b)
        end_b.record(stream_b)
    
        # Make sure both streams have completed before measuring time
        stream_a.synchronize()
        stream_b.synchronize()
        elapsed_time_a = start_a.elapsed_time(end_a)
        elapsed_time_b = start_b.elapsed_time(end_b)

        lats_a.append(elapsed_time_a)
        lats_b.append(elapsed_time_b)

        print(f"Run {i+1}: {kernel_a.__class__.__name__} 1 took {elapsed_time_a:.2f} ms, {kernel_b.__class__.__name__} 2 took {elapsed_time_b:.2f} ms")
    
    print(f"P90 latency for {kernel_a.__class__.__name__} 1 colocated: {np.quantile(lats_a, 0.9):.2f} ms")
    print(f"P90 latency for {kernel_b.__class__.__name__} 2 colocated: {np.quantile(lats_b, 0.9):.2f} ms")
    print("-" * 50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_a", type=str, required=True, help="Config file of the workload kernel")
    parser.add_argument("--config_b", type=str, required=True, help="Config file of the interference kernel")
    parser.add_argument("--tb_a", type=int, default=64, help="Number of thread blocks for kernel A")
    parser.add_argument("--tb_b", type=int, default=68, help="Number of thread blocks for kernel B")
    parser.add_argument("--num_floats_a", type=int, default=7864320, help="Number of floats for kernel A")
    parser.add_argument("--num_floats_b", type=int, default=5242880, help="Number of floats for kernel B")
    parser.add_argument("--num_runs", type=int, default=5, help="Number of runs")
    parser.add_argument("--run_alone", action="store_true", help="Run kernel A alone")
    args = parser.parse_args()

    # read configs
    config_a = read_config(args.config_a)
    config_b = read_config(args.config_b)

    # initialize global data
    data = GlobalData(config_a["init_args"]["shared_lib"], True)
    
    # update configs
    config_a["init_args"]["global_data"] = data
    config_b["init_args"]["global_data"] = data
    config_a["init_args"]["idx"] = 0
    config_b["init_args"]["idx"] = 1
    config_a["init_args"]["num_floats"] = args.num_floats_a
    config_b["init_args"]["num_floats"] = args.num_floats_b
    config_a["run_args"]["num_tb"] = args.tb_a
    config_b["run_args"]["num_tb"] = args.tb_b
    config_a["run_args"]["num_floats"] = args.num_floats_a
    config_b["run_args"]["num_floats"] = args.num_floats_b
    config_a["init_args"].pop("use_gcontexts")
    config_b["init_args"].pop("use_gcontexts")
    
    # initialize kernel classes
    kernel_a = kernel_name_dict[config_a["kernel_name"]](**config_a["init_args"])
    kernel_b = kernel_name_dict[config_b["kernel_name"]](**config_b["init_args"])

    # get stream for each kernel -> required for cuda events
    stream_a = torch.cuda.get_stream_from_external(data.get_stream_ptr(0))
    stream_b = torch.cuda.get_stream_from_external(data.get_stream_ptr(1))
    
    # execute each kernel in isolation
    run_alone(kernel_a, config_a["run_args"], stream_a, args.num_runs, 1)
    run_alone(kernel_b, config_b["run_args"], stream_b, args.num_runs, 2)
    
    # run kernels colocated
    if not args.run_alone:
        run_colocated(
            kernel_a,
            kernel_b,
            config_a["run_args"],
            config_b["run_args"],
            stream_a,
            stream_b,
            args.num_runs
        )