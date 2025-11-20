# Interference Kernels

This directory contains the CUDA microbenchmarks used to stress individual GPU subsystems. These kernels are compiled into a shared library that is loaded at runtime by the vLLM engine during spatial colocation experiments.

## Building the shared library
Before building, ensure **that `CMAKE_CUDA_ARCHITECTURES` is set to the compute capability of the GPU on which you plan to run the experiments**. If this value is incorrect, the resulting kernels may exhibit undefined behavior.

To build the shared library:

```bash
mkdir -p build && cd build
cmake .. && make
```

The library will be compiled as `libinterference_kernels.cu` into the `build` folder.

## Passing the shared library as absolute path to the config
The shared library must be loaded at runtime. Each experiment specifies the absolute path to the compiled library in its corresponding `config.json` file.
For example, the following configuration (excerpted from `compute_config.json`) shows how to pass the absolute path via the `init_args.shared_lib` field:
```json
{
    "kernel_name": "ComputeKernel",
    "init_args": {
        "shared_lib": "/home/elpaul/vllm_profile/vllm/interference/build/libinterference_kernels.so",
        "num_floats": 128
    },
    "run_args": {
        "num_tb": 82,
        "num_threads_per_block": 128,
        "num_itrs": 10000000
    }
}
```