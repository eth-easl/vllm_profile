# GEMM Shared Memory Interference
This subfolder contains supporting code and scripts for measuring the sensitivity of Genral Matrix Matrix Multiplication (GEMM) to interference in shared memory. The relevant section of the paper is **4.4.1**. We use the `SharedMemCopyKernel` in order to create interference in shared memory. By controlling the memory access stride, we can control the resulting number of bank conflicts in shared memory and can thereby increase the pressure on the Shared Memory Pipeline Utilization.

## Prerequisities
1. Don't forget to compile the interference kernels for your GPU architecture into the `libinterference_kernels.so` library.
2. You need to have [PyTorch](https://pytorch.org) installed.

## Measuring Inteference under Colocation
Measure the performance of GEMM while colocated to an interference kernel in shared memory. The script will first measure the performance of the GEMM kernel when run in isolation and then colocate it next to the interference kernel. It will therefore launch one long running instance of the `SharedMemCopyKernel` supposed to overlap with all the executions of the GEMM kernel. Make sure to adapt the input arguments based on your runtime environment and GPU.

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

## Collecting the nsys trace
To ensure that both kernels are overlapping during colocation, you can collect the Nsight Systems Trace with the script. If necessary increase [num_itrs](./run_gemm.py#L76) inside the kernel to ensure it properly overlaps with all GEMM executions.

```bash
bash nsys_profile_colocation.sh
```