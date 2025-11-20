# LLM Shared Memory Interference

This directory contains supporting code and scripts for measuring the sensitivity of **LLM token generation** to interference in **shared memory**. The corresponding evaluation appears in **Section 4.4.1** of the paper.

We use the `SharedMemCopyKernel` to introduce controlled pressure on shared memory. By adjusting the memory access **stride**, we control the number of shared memory **bank conflicts**, thereby increasing shared memory pipeline utilization and inducing interference.


**Note:** The experiment presented in the paper focuses on matrix multiplication (GEMM). The corresponding standalone GEMM experiment is available [here](../gemm/).

## Prerequisites
Before running the experiments:
1. Compile the interference kernels for your GPU architecture to produce the `libinterference_kernels.so` library.
2. In your `shared_mem_copy_kernel_config.json` configuration file, ensure that:
    - `shared_lib` points to the absolute path of `libinterference_kernels.so`.
    - `num_tb` and `num_threads_per_block` are chosen appropriately for your GPU.
    - `intra_sm = true` and `use_gcontexts = false`, since this is an **intra-SM** experiment and should **not** use CUDA Green Contexts.

## Measuring TBT latency of the full model in the decode phase
```bash
bash bench_full_decode.sh
```

This script measures the **Time Between Tokens (TBT)** during the decode phase of an LLM. It also generates an `nsys` trace to confirm temporal overlap between the interference kernel and token generation.

Important considerations:
- **Changing the LLM model**: Update the `NUM_HIDDEN_LAYERS` variable to match the model you are profiling.
This prevents accidentally running the model with an incomplete configuration due to previously cached metadata.
- **Verifying the `nsys` trace**: Ensure that the interference kernel runs throughout the full decode interval.
If it does not, increase the number of iterations (`num_itrs`) in `shared_mem_copy_kernel_config.json`.

## Measuring Single Hidden Layer Latency During Decode
```bash
bash bench_single_layer.sh
```

This script measures the latency of a **single hidden layer** during the decode phase (`NUM_HIDDEN_LAYERS=1`). It facilitates fine-grained analysis of interference effects on individual layers.

## Collecting Shared Memory Utilization Metrics
```bash
bash ncu_profile_single_layer.sh
```
This script profiles the decode phase using Nsight Compute and collects per-kernel metrics for the hidden layer.

## Plotting the kernel slowdown
The `generate_plots.sh` script generates slowdown plots for each kernel in a single hidden layer, across different batch sizes and input prompt lengths.