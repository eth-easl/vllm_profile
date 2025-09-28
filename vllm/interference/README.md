# Interference Kernels

## Building the shared library
Before building **make sure to set the `CMAKE_CUDA_ARCHITECTURES` variable to the GPU you are running on**. You may otherwise run into undefined behvior.

```bash
mkdir -p build && cd build
cmake .. && make
```

The library will be compiled as `libinterference_kernels.cu` into the `build` folder.

## Passing the shared library as absolute path to the config
The shared library needs to be loaded at runtime. The current way of doing this is to specify the absolute path to the shared library in the `config.json` file. As example consider the `compute_config.json` file
```json
{
    "kernel_name": "ComputeKernel",
    "init_args": {
        "shared_lib": "/scratch/elpaul/vllm_profile/vllm/interference/build/libinterference_kernels.so",
        "num_floats": 128
    },
    "run_args": {
        "num_tb": 82,
        "num_threads_per_block": 128,
        "num_itrs": 10000000
    }
}
```