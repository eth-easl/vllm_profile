# Memory Bandwidth Interference

This subfolder contains supporting code and scripts for measuring the sensitivity of memory bandwidth interference. The relevant section in the paper is **4.3**. We use a `CopyKernel` to but pressure on the memory bandwidth. By using vectorized instructions and increasing the number of thread blocks (thereby increasing the number of threads) of the interference kernel we increase the amount of data copied per instance of time putting higher pressure on the bandwidth. The paper experiment was exectued on an NVIDIA H100 GPU.

## Prerequisites
1. Don't forget to compile the interference kernels for your GPU architecture into the `libinterference_kernels.so` library.
2. In your `mem_bw_config.json` file, ensure that
    - `shared_lib` points to your `libinterference_kernels.so` library.
    - `num_tb` and `num_threads_per_block` are set with respect to the GPU that you are running on.
    - `inter_sm = True` and `use_gcontexts = True` since we are running some inter-SM experiments and want to use CUDA Green

## Measuring TBT latency of the full model in the decode phase
```bash
bash bench_full_decode.sh
```

The `bench_full_decode.sh` script measures the Time Between Tokens (TBT) latency of an LLM. In addition, it generates an `nsys` trace so you can verify that token generation and the interference kernel overlap. You may adjust the values of the different variables as needed. Pay attention to:
- **Changing the LLM model**: Ensure that you profile the entire model with all its hidden layers by updating the `NUM_HIDDEN_LAYERS` variable accordingly. This variable primarily serves as a safeguard to prevent accidentally running the model with fewer hidden layers due to a previously cached version.
- **Verifying the `nsys` trace**: Check that the interference kernel runs for the full duration of token generation. Otherwise update the number of iterations in `mem_bw_config.json` if necessary.

## Collect the NCU profile of the interference kernel
```bash
bash ncu_profile_mem_interf_kernel.sh
```
Run the above script to collect the NCU metric for the interfernce kernel when running on a restriced number of SMs using CUDA green context.