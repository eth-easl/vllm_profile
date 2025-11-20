# GEMM Shared Memory Interference

This directory contains supporting code and scripts for measuring the sensitivity of **General Matrix–Matrix Multiplication (GEMM)** to interference in **shared memory**. The corresponding evaluation appears in **Section 4.4.1** of the paper.

We use the `SharedMemCopyKernel` to introduce controlled pressure on shared memory. By adjusting the memory access **stride**, we vary the degree of shared memory **bank conflicts**, thereby increasing shared memory pipeline utilization and inducing interference.

## Prerequisities
1. Compile the interference kernels for your GPU architecture to produce the `libinterference_kernels.so` library.
2. You need to have [PyTorch](https://pytorch.org) installed.

## Measuring Inteference under Colocation
The `run_gemm.py` script measures GEMM performance under two conditions:
1. **Isolation**:  GEMM runs without interference.
2. **Colocation**: GEMM runs concurrently with a long-running instance of `SharedMemCopyKernel`, configured to remain active throughout all GEMM executions.

Customize the GEMM dimensions and shared memory interference parameters based on your system and GPU:

```code
python3 run_gemm.py \
    --m <dim_m> \
    --n <dim_n> \
    --k <dim_k> \
    --shared_lib <path to libinterference_kernels.so> \
    --num_floats <number of floats to be copied in shared memory> \
    --stride <access stride, controls the number of bank conflicts> \
    --num_tb <number of thread blocks> \
    --num_threads_per_tb <number of threads per thread block> \
    --num_runs <number of runs of the experiment>
```

Ensure that the kernel runtime is sufficiently long to overlap with the full sequence of GEMM executions.

## Collecting the Nsight Systems Trace
To verify that GEMM and the interference kernel overlap temporally during colocation, you may collect an Nsight Systems trace:


```bash
bash nsys_profile_colocation.sh
```

If necessary, increase [num_itrs](./run_gemm.py#L76) to ensure that the interference kernel runs long enough to overlap all GEMM launches.