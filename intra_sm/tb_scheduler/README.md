# Thread Block Scheduler Interference

This directory contains the supporting code for the **Thread Block Scheduler** interference experiment described in **Section 4.2** of the paper.

We use the Llama3.1-8B model together with a `SleepKernel` to demonstrate that the GPU thread block scheduler may **serialize kernel execution** when insufficient SM resources remain to schedule thread blocks from multiple kernels concurrently. The experiment in the paper was conducted on an **NVIDIA H100** GPU.

## Prerequisites
Before running the experiments:
1. Compile the interference kernels for your GPU architecture to produce the `libinterference_kernels.so` library.
2. In your `sleep_config.json` configuration file, ensure that:
    - `shared_lib` points to the absolute path of `libinterference_kernels.so`.
    - `num_tb` and `num_threads_per_block` are chosen appropriately for your GPU.
    - `intra_sm = true` and `use_gcontexts = false`, since this is an **intra-SM** experiment and should **not** use CUDA Green Contexts.

## Running the experiment
```bash
bash bench_tb.sh
```

This script performs two runs:
1. **Baseline**: The model is executed in isolation on the full GPU.
2. **Colocation**: The model is executed concurrently with the `SleepKernel` for the specified batch size and input prompt length.

For both runs, the script generates an **Nsight Systems trace**. You can inspect these traces to determine whether kernel execution proceeds concurrently or becomes serialized due to thread block scheduling constraints.