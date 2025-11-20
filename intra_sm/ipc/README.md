# IPC Interference

This directory contains supporting code and scripts for measuring the sensitivity of LLM token generation to **warp scheduler interference** (IPC interference). The relevant evaluation appears in **Section 4.4.2** of the paper.

We use a `ComputeKernel` to exert pressure on the warp scheduler. By adjusting the Instruction-Level Parallelism (ILP) of the compute kernel, we control the rate at which instructions are issued and thereby modulate the amount of interference introduced.
The experiments in the paper were executed on an NVIDIA RTX 3090 GPU.

## Prerequisites
Before running the experiments:
1. Compile the interference kernels for your GPU architecture to produce the `libinterference_kernels.so` library.
2. In your `compute_config.json` configuration file, ensure that:
    - `shared_lib` points to the absolute path of `libinterference_kernels.so`.
    - `num_tb` and `num_threads_per_block` are chosen appropriately for your GPU.
    - `intra_sm = true` and `use_gcontexts = false`, since this is an **intra-SM** experiment and should **not** use CUDA Green Contexts.

## Measuring TBT Latency During the Full Decode Phase
```bash
bash bench_full_decode.sh
```

This script measures the **Time Between Tokens (TBT)** during the decode phase of an LLM. It also generates an `nsys` trace to verify temporal overlap between the interference kernel and token generation.

Important considerations:
- **Changing the LLM model**: Update the `NUM_HIDDEN_LAYERS` variable to match the model you are profiling.
This prevents accidentally running the model with an incomplete configuration due to previously cached metadata.
- **Verifying the `nsys` trace**: Ensure that the interference kernel runs throughout the full decode interval.
If it does not, increase the number of iterations (`num_itrs`) in `compute_config.json`.

## Measuring Single Hidden Layer Latency During Decode
```bash
bash bench_single_layer.sh
```

The script measures the latency of a single hidden layer in the decode phase (`NUM_HIDDEN_LAYERS=1`). It simplifies analysis of per-layer interference effects (see Figure 5 in the paper).

## Collecting IPC Metrics for Kernels in the Hidden Layer
```bash
bash ncu_profile_single_layer.sh
```
This script runs Nsight Compute on the decode phase and collects `sm__inst_issued.avg.per_cycle_active` (IPC) for each kernel executed within the hidden layer.

## Plotting the kernel slowdown
The `generate_plots.sh` script generates slowdown plots for each kernel in a single hidden layer, across different batch sizes and input prompt lengths.