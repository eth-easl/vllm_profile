# Memory Bandwidth Interference

This directory contains supporting code and scripts for measuring application sensitivity to **memory bandwidth interference**. The corresponding evaluation appears in **Section 4.3** of the paper.

The experiment uses a `CopyKernel` to apply controlled pressure on global memory bandwidth.
By employing vectorized loads/stores and increasing the number of thread blocks (and therefore the number of active threads), the kernel increases the volume of data transferred per unit time, thereby exerting progressively higher bandwidth pressure.

The experiments in the paper were executed on an NVIDIA H100 GPU.

## Prerequisites
Before running the experiments:
1. Compile the interference kernels for your GPU architecture to produce the `libinterference_kernels.so` library.
2. In your `mem_bw_config.json` configuration file, ensure that:
    - `shared_lib` points to the absolute path of `libinterference_kernels.so`.
    - `num_tb` and `num_threads_per_block` are chosen appropriately for your GPU.
    - `inter_sm = true` and `use_gcontexts = true`, since the experiment includes **inter-SM** measurements using **CUDA Green Contexts**.

## Measuring TBT Latency in the Decode Phase
To measure the **Time Between Tokens (TBT)** latency of an LLM during decode under memory bandwidth interference:
```bash
bash bench_full_decode.sh
```

This script:
- Measures per-token latency for the full model, and
- Generates an `nsys` trace to verify temporal overlap between the LLM decode phase and the interference kernel.

### Important Considerations
- **Changing the LLM model**: Update the `NUM_HIDDEN_LAYERS` variable to match the model you are profiling.
This prevents accidentally running the model with an incomplete configuration due to previously cached metadata.
- **Verifying the `nsys` trace**: Ensure that the interference kernel runs throughout the full decode interval.
If it does not, increase the number of iterations (`num_itrs`) in `mem_bw_config.json`.

## Collecting Nsight Compute Profiles of the Interference Kernel
To collect Nsight Compute metrics for the interference kernel running on a restricted number of SMs under a CUDA Green Context:

```bash
bash ncu_profile_mem_interf_kernel.sh
```

This profile characterizes the bandwidth demand of the kernel in isolation and serves as the baseline for interpreting colocation results.