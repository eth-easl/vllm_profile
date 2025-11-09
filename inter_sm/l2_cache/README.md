# L2 Cache Inteference

This subfolder contains supporting code and scripts for measuring the sensitivity of L2 cache polution. The relevant section of the paper is **4.3**. We launch two instances of the `CopyKernel` on disjoint sets of Streaming Multiprocessors (using CUDA green contexts). The `CopyKernel` iterates over an array of input elements, accumulates 4 consecutive floats and stores the result into a different output array. For this experiment we're maximizing for shared memory by setting `set_percentage=True` in the config.

## Prerequisites
1. Don't forget to compile the interference kernels for your GPU architecture into the `libinterference_kernels.so` library.
2. In your `compute_config.json` file, ensure that
    - `shared_lib` points to your `libinterference_kernels.so` library.
    - `num_tb` and `num_threads_per_block` are set with respect to the GPU that you are running on
    - `inter_sm = True` and `use_gcontexts = True` since we are running an inter-SM experiment and want to use CUDA Green Contexts for partitioning the SMs

## Collecting the NCU profile of the CopyKernel when running in isolation
```bash
bash ncu_profile_interference.sh
```

This will collect the L2 hit rate and L2 throughput when the CopyKernel is running on a restricted number of SMs. Make sure to adjust the loop range for `NUM_FLOATS` based on the L2 cache size of the GPU that you are running on.

## Measuring the L2 cache polution during colocation
```bash
bash bench_l2_interference.sh
```

This will launch two instances of the `CopyKernel` and colocate them on disjoint sets of SMs. Ensure again that you adjust the loop range for `NUM_FLOATS` based on the L2 cache size of the GPU that you are running on.

## Plotting the slowdown
```bash
python3 plot_l2.py --input_folder <path to results>
```

In order to plot the results, ensure that you have collecte both the NCU profiles and inferference benchmark results and that both are written to the same folder.