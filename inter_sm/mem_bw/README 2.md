# Measuring/Plotting TPOT latency with full model

1. Compile for GPU architecture you're running on if not already done

2. Gather necessary NCU metrics from the interference (copy) kernel
```bash
bash inter_sm/mem_bw/ncu_profile_mem_interf_kernel.sh
```

3. Measure the TPOT latency for the full model
```bash
bash inter_sm/mem_bw/nsys_benchmark_mem_full_model.sh
```