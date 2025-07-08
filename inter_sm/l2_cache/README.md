# Measuring/Plotting TPOT latency with full model

1. Compile for GPU architecture you're running on if not already done

2. Gather necessary NCU metrics from the interference (copy) kernel
```bash
bash inter_sm/l2_cache/ncu_profile_l2_interf_kernel.sh 
```

3. Measure the TPOT latency for the full model
```bash
bash inter_sm/l2_cache/nsys_benchmark_l2_full_model.sh 
```

# Measuring/Plotting slowdown per kernel

1. Compile for GPU architecture you're running on if not already done

2. Benchmark the latency of the model with a single hidden layer while colocated next to the copy kernel that subsequently increases the amount of data copied

```bash
bash inter_sm/l2_cache/nsys_benchmark_l2_single_layer.sh 
```

3. Collect the NCU metrics of each kernel of the model with a single layer if not already done

```bash
bash inter_sm/ncu_prof_model_single_layer.sh
```

4. Generate the plots and adjust the batch size, prompt size
```bash
bash inter_sm/l2_cache/generate_l2_kernel_trace_plots.sh
```