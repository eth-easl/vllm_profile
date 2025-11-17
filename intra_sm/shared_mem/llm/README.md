# LLM Shared Memory Interference

This subfolder contains supporting code and scripts for measuring the sensitivity of LLM token generation to interference in shared memory. The relevant section of the paper is **4.4.1**. We use the `SharedMemCopyKernel` in order to create interference in shared memory. By controlling the memory access stride, we can control the resulting number of bank conflicts in shared memory and can thereby increase the pressure on the Shared Memory Pipeline Utilization.

**Note:** The experiment presented in the paper uses matix multiplication and the corresponding code can be found [here](../gemm/).

## Prerequisites
1. Don't forget to compile the interference kernels for your GPU architecture into the `libinterference_kernels.so` library.
2. In your `compute_config.json` file, ensure that
    - `shared_lib` points to your `libinterference_kernels.so` library.
    - `num_tb` and `num_threads_per_block` are set with respect to the GPU that you are running on.
    - `intra_sm = True` and `use_gcontexts = False` since we are running some intra-SM experiments and do NOT want to use CUDA Green

## Measuring TBT latency of the full model in the decode phase
```bash
bash bench_full_decode.sh
```

The `bench_full_decode.sh` script measures the Time Between Tokens (TBT) latency of an LLM. In addition, it generates an `nsys` trace so you can verify that token generation and the interference kernel overlap. You may adjust the values of the different variables as needed. Pay attention to:
- **Changing the LLM model**: Ensure that you profile the entire model with all its hidden layers by updating the `NUM_HIDDEN_LAYERS` variable accordingly. This variable primarily serves as a safeguard to prevent accidentally running the model with fewer hidden layers due to a previously cached version.
- **Verifying the `nsys` trace**: Check that the interference kernel runs for the full duration of token generation. Otherwise update the number of iterations in `compute_config.json` if necessary. A new instance of the interference kernel is launched for each token decode iteration. For example, if you generate 5 decode tokens, 5 instances of the interference kernel will be launched.

## Measuring the latency of a single hidden layer in the decode phase
```bash
bash bench_single_layer.sh
```

The `bench_single_layer.sh` script measures the latency of a single hidden layer in the decode phase (`NUM_HIDDEN_LAYERS=1`). This helper script makes it easier to analyze the effect of interference on a single hidden layer.

## Collecting the Shared Memory Utilization metric for each kernel in the hidden layer
```bash
bash ncu_profile_single_layer.sh
```
The script runs the NCU profiler on the decode phase and collects the `sm__inst_issued.avg.per_cycle_active` (IPC) metric for each kernel in the hidden layer.

## Plotting the kernel slowdown
The `generate_plots.sh` script generates slowdown plots for each kernel in a single hidden layer, across different batch sizes and input prompt lengths.