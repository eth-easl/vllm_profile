# L2 Cache Inteference

This directory contains supporting code and scripts for measuring application sensitivity to **L2 cache pollution**. The corresponding evaluation appears in **Section 4.3** of the paper.

The experiment launches two instances of the `L2Kernel` on **disjoint sets of Streaming Multiprocessors (SMs) using CUDA Green Contexts.** For this experiment we maximize shared memory usage by setting set_percentage=True in the configuration file.

## Prerequisites
Before running the experiments:
1. Compile the interference kernels for your GPU architecture to produce the `libinterference_kernels.so` shared library.
2. In your `compute_config.json` file, ensure that
    - `shared_lib` points to the absolute path of `libinterference_kernels.so`.
    - `num_tb` and `num_threads_per_block` are set appropriately for your GPU
    - `inter_sm = True` and `use_gcontexts = True` because this is an inter-SM experiment using CUDA Green Contexts for SM partitioning.

## Collecting Nsight Compute Profiles (Isolated CopyKernel)
To collect profiling data for the CopyKernel running in isolation:
```bash
bash ncu_profile_interference.sh
```

This script collects L2 hit rate and L2 throughput for the kernel when restricted to a subset of SMs. You must adjust the loop range for `NUM_FLOATS` according to the L2 cache size of the GPU you are using.

## Measuring L2 Cache Pollution During Colocation
To measure L2 cache interference during colocation:
```bash
bash bench_l2_interference.sh
```

This launches two `L2Kernel` instances, each bound to a different set of SMs via CUDA Green Contexts. Adjust the `NUM_FLOATS` range according to the GPU’s L2 cache size to ensure the working set is appropriate for the experiment.

## Plotting the slowdown
```bash
python3 plot_l2.py --input_folder <path to results>
```

Ensure that the directory passed to `--input_folder` contains:
- The Nsight Compute profiles, and
- The colocation benchmark results
Both output types must reside in the **same folder** for the plotting script to function correctly.