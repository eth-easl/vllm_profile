# Understanding GPU interference one level deeper
This repository contains the supporting code for our paper Understanding GPU interference one level deeper. We provide a framework to measure the interference of LLM token generation subject to interference from a suite of CUDA kernels specifically tailored to exercise resource on specific GPU resources. This repository is built on top of a fork from the [vllm-project](https://github.com/vllm-project/vllm) from May 2025.

## Repository Structure
The following folder/files contain the most important additions/modifications to the initial vllm-project:
- `vllm/interference`: The directory contains the suite of CUDA kernels that genearate interference across different GPU resources and helper code to invoke these kernels from Python. See [TODO] for more infos.
- `vllm/v1/worker/gpu_model_runner.py`: This file has been modified to inject interference kernels along the vLLM engine at different points in the token generation process.
- `inter_sm/`: This folder contains the scritps for experiments related to Inter-SM interference. (Paper section 4.3)
- `intra_sm/`: This folder contains the scripts for experiments related to Intra-SM interference. (Paper sections 4.2 and 4.4)
- `main.py`: This file is the main entrypoint to launch the paper experiments.

## Requirements and Installations
### Prerequisites
The experiments require the following dependencies:
- cmake >= 3.22
- C++17 or later
- ideally CUDA >= 12.9 (we have experienced some issues when trying to NCU profile some LLMs with CUDA < 12.9, see [this thread](https://forums.developer.nvidia.com/t/illegal-instruction-error-715-when-profiling-vllm-with-ncu/333709))

### Compilation Instructions
Prior to running the experiments you need to compile the `libinterference_kernels.so` shared library that contains the interference kernels inside `vllm/interference`.

1. Make sure that you compile them for the GPU architecture that you are running on. Update the Compute Capability in `CMakeLists.txt`:
```bash
set(CMAKE_CUDA_ARCHITECTURES 90)
```

2. Build the library
```bash
cd vllm/interference
mkdir -p build && cd build
cmake .. && make
```

### Configure HuggingFace environment variables and download models
The LLMs run as part of our experiments are downloaded from HuggingFace. The experiments will make changes to the models' `config.json` file and expect them to be cached inside the `./.cache/huggingface` folder. We therefore suggest to create an `.env` file that holds your `HF_TOKEN` and sets the `HF_HOME` variable. The file will be loaded in `main.py`.

```bash
# .env
HF_TOKEN=hf_...
HF_HOME=~/vllm_profile/.cache/huggingface
```

We suggest to download the models prior to running the experiments.

```bash
python3 main.py --model gemma-1b
```

## Running Experiments
Head to each of the experiment subfolders. They contain detailed instructions to run them.

## Modifications made to vLLM
To measure the effect of GPU interference on the token generation process, we have made a few slight changes to the vLLM repository that we will highlight below:

### Use separate streams for the vLLM engine and the interference kernels
In order to be able to colocate both the LLM and the interference kernel on the same GPU (and potentially on the same SM), we're creating two CUDA streams. The [first stream](vllm/v1/worker/gpu_model_runner.py#L147) is always used for the vLLM engine while the [second stream](vllm/v1/worker/gpu_model_runner.py#L153) is used for the interference kernel.

The CUDA streams are created in [here](vllm/interference/interference_kernels.cu#L299) and based on the configuration they may be asssociated with a [CUDA green context](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html).

```c++
extern "C" GlobalContextInfo* init(bool use_gcontext)
{
    GlobalContextInfo* ginfo = (GlobalContextInfo*)malloc(sizeof(GlobalContextInfo));
    if (use_gcontext) {
        initialize_green_contexts(ginfo);
        ginfo->has_gcontext = true;
    }
    else {
        CUDACHECK(cudaStreamCreateWithFlags(&(ginfo->streams[0]), cudaStreamNonBlocking));
        CUDACHECK(cudaStreamCreateWithFlags(&(ginfo->streams[1]), cudaStreamNonBlocking));
        ginfo->has_gcontext = false;
    }
    return ginfo;
}
```

We use CUDA green contexts for `inter_sm` experiments to ensure that the kernels in both streams run on disjoint sets of SMs. Contrary to common belief [CUDA MPS](https://docs.nvidia.com/deploy/mps/index.html) does not enforce mutual exclusions of SMs between MPS clients when setting limits. It only restricss the maximum number of SMs available to a client.

### A config.json file to specify the interference kernel
Interference kernels are wrapped into classes inside [inter_funcs.py](vllm/interference/inter_funcs.py). For each experiment we pass a `config.json` file that contains the necessary arguments for initializing the wrapper class (`init_args`), launching the interferece kernels (`run_args`) and other potentially required arguments.

```json
# config.json file for the IPC experiment
{
  "kernel_name": "ComputeKernel",
  "init_args": {
    "shared_lib": "/home/elpaul/vllm_profile/vllm/interference/build/libinterference_kernels.so",
    "num_floats": 128,
    "use_gcontexts": false
  },
  "run_args": {
    "num_tb": 82,
    "num_threads_per_block": 128,
    "num_itrs": 7000000,
    "kernel_name": "fma_fp32_ilp4"
  },
  "num_requests": 0,
  "inter_sm": false,
  "intra_sm": true
}
```

### CUDA events and thread barriers
Inisde the [execute_model](vllm/v1/worker/gpu_model_runner.py#L1111) function, we use CUDA events and thread barriers to synchornize both streams and ensure that the main thread can launch an interference kernel at the beginning of each decode iteration, allowing us the interference impact on each single generated token.

## Citation
If you use our benchmarks, please cite our paper
```bibtex
TODO
```