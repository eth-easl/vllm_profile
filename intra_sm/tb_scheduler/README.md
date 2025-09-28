# Thread Block Scheduler Interference

This subfolder contains the supporting code for the Thread Block Scheduler interference experiment in section 4.2 of the paper. We use the Llama3.1-8B model and a `SleepKernel` to showcase that the thread block scheduler will serialize kernels rather than executing them concurrently if there are not enough SM resources left anymore to schedule the thread blocks of the second kernel. We have conducted the experiment on an H100 GPU.

For the experiment, update the `sleep_config.json` file, such that:
- `num_tb` and `num_threads_per_block` are set with respect to the GPU that you are running on
- `intra_sm = True` and `use_gcontexts = False` since we are running some intra-SM experiments and do NOT want to use CUDA Green Contexts for partitioning the SMs

## Running the experiment
```bash
sh bench_tb.sh
```

The script will run the model in isolation on the entire GPU first and then run the model when colocated with the `sleep` kernel for a given batch and input prompt size. It will generate an `nsys` trace for both executions, that you can use to verify whether the execution is serialized or not.