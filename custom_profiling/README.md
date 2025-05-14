### For profiling and plotting

1. Get the NCU and NSYS traces as described in [profile_ncu.sh](profile_ncu.sh) and [profile_nsys.sh](profile_nsys.sh)

2. Extract traces in CSV format:

* For NSYS:

```bash
nsys stats --report cuda_gpu_trace --force-export=true --force-overwrite true --format csv,column --output .,- debug/test_decode_4.nsys-rep
```

* For NCU: One way is to load the .ncu-rep file in the UI and export as csv, or you can directly profile in csv format.

3. Get necessary info from NCU csv file:

```bash
python process_profiles.py --ncu_file <NCU_CSV_FILE> --output_file <OUTPUT_FILE>
```

4. Align traces and plot the metric you want (e.g. SMs_needed). The metrics are the headers of the processed ncu csv file from the previous step

```bash
python align_and_plot.py --nsys_file <NSYS_CSV_FILE>  --ncu_file <NCU_CSV_FILE> --metric SMs_needed --output_dir <OUTPUT_DIR>
```
