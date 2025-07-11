import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
from pathlib import Path
import numpy as np

base_dir = os.path.dirname(__file__)
BASE_DIR_DATA = f"{base_dir}/data"
BASE_DIR_FIGURES = f"{base_dir}/figures"

FIGSIZE = (6, 4)

def read_timing_data(csv_file):
    """Read CSV file and extract first step time and average of tpot steps."""
    df = pd.read_csv(csv_file)
    

    prefill_time = df.iloc[0]['time_ms']
    tpot_steps = df.iloc[1:]['time_ms']
    
    return prefill_time, tpot_steps

def process_directory(base_dir):
    """Process all CSV files in the directory and extract timing data."""

    csv_files = glob.glob(os.path.join(base_dir, "*.csv"))
    
    data = {}
    baseline_prefill = None
    baseline_tpot_avg = None
    
    for csv_file in csv_files:
        filename = Path(csv_file).stem
        try:
            gctx_sm = filename
            prefill, tpots = read_timing_data(csv_file)

            # Set baseline from 100.csv
            if gctx_sm == "full":
                baseline_prefill = prefill
                baseline_tpot_avg = tpots.mean()
            else:
                data[int(gctx_sm)] = {
                    'prefill': prefill,
                    'avg_tpot': tpots.mean(),
                    'tpots': tpots,
                }
            
    
        except ValueError as e:
            print(f"Error while parsing file name '{filename}' (should be int): {e}")
        except Exception as e:
            print(f"Error processing {csv_file}: {e}")
    
    if baseline_prefill is None or baseline_tpot_avg is None:
        raise ValueError("100.csv not found or couldn't be processed for baseline")

    normalized_data = {}
    for filename, times in data.items():
        normalized_data[filename] = {
            'prefill_normalized': times['prefill'] / baseline_prefill,
            'avg_tpot_normalized': times['avg_tpot'] / baseline_tpot_avg,
            'tpots_normalized': times['tpots'] / baseline_tpot_avg,
        }
    
    return normalized_data

def get_averages_from_all_runs(base_dir):
    """Process multiple experiment runs and calculate average normalized data."""
    
    # Find all subdirectories (experiment iterations)
    subdirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    
    if not subdirs:
        raise ValueError(f"No subdirectories found in {base_dir}")
    
    print(f"Found {len(subdirs)} experiment iterations: {subdirs}")
    
    all_normalized_data = []
    
    for subdir in subdirs:
        subdir_path = os.path.join(base_dir, subdir)
        try:
            normalized_data = process_directory(subdir_path)
            all_normalized_data.append(normalized_data)
            print(f"Processed iteration: {subdir} ({len(normalized_data)} files)")
        except Exception as e:
            print(f"Error processing iteration {subdir}: {e}")
    
    if not all_normalized_data:
        raise ValueError("No valid experiment iterations found")
    
    # Calculate averages across all iterations
    # First, get all unique MPS percentages
    all_gctx_sm_counts = set()
    for data in all_normalized_data:
        all_gctx_sm_counts.update(data.keys())
    
    averaged_data = {}
    for gctx_sm_count in all_gctx_sm_counts:
        prefill_values = []
        avg_tpot_values = []
        tpot_values = pd.Series()
        
        for data in all_normalized_data:
            if gctx_sm_count in data:
                prefill_values.append(data[gctx_sm_count]['prefill_normalized'])
                avg_tpot_values.append(data[gctx_sm_count]['avg_tpot_normalized'])
                tpot_values = pd.concat([tpot_values, data[gctx_sm_count]['tpots_normalized']])
        
        if prefill_values:
            averaged_data[gctx_sm_count] = {
                'prefill_normalized': np.mean(prefill_values),
                'avg_tpot_normalized': np.mean(avg_tpot_values),
                'tpot_normalized': np.mean(tpot_values),
                'prefill_std': np.std(prefill_values),
                'avg_tpot_std': np.std(avg_tpot_values),
                'tpot_std': np.std(tpot_values),
                'num_samples': len(prefill_values),
                'num_tokens': len(tpot_values),
            }
    
    return averaged_data

def _make_empty_fig():
    plt.figure(figsize=FIGSIZE)
        
    plt.xlabel('GCTX SM Count')
    plt.ylabel('Normalized Time')

def _finalize_and_save_fig(output_path=None, xticks=None):

    plt.legend()
    plt.grid(True, alpha=0.3)

    if xticks is not None:
        plt.xticks(xticks)
    
    # Add horizontal line at y=1 (baseline)
    plt.axhline(y=1, color='red', linestyle='--', alpha=0.5, label='Baseline')
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {output_path}")
    
    plt.show()

def create_plot(normalized_data, output_path=None):

    """Create a plot with two series showing normalized timing data."""

    sorted_items = sorted(normalized_data.items())
    
    mps_percs = [item[0] for item in sorted_items]
    prefill_normalized = [item[1]['prefill_normalized'] for item in sorted_items]
    avg_tpot_normalized = [item[1]['avg_tpot_normalized'] for item in sorted_items]
    
    _make_empty_fig()
    
    # Plot both series
    plt.plot(mps_percs, avg_tpot_normalized, marker=None, label='TPOT', linewidth=2)
    # plt.plot(mps_percs, prefill_normalized, marker=None, label='Prefill (Normalized)', linewidth=2)
    
    _finalize_and_save_fig(output_path, xticks=mps_percs)
    

def create_plot_with_error_bars(averaged_data, output_path=None):
    """Create a plot with error bars showing averaged normalized timing data."""
    
    sorted_items = sorted(averaged_data.items())
    
    gctx_sm_counts = [item[0] for item in sorted_items]
    prefill_means = [item[1]['prefill_normalized'] for item in sorted_items]
    avg_tpot_means = [item[1]['avg_tpot_normalized'] for item in sorted_items]
    tpot_means = [item[1]['tpot_normalized'] for item in sorted_items]
    prefill_stds = [item[1]['prefill_std'] for item in sorted_items]
    avg_tpot_stds = [item[1]['avg_tpot_std'] for item in sorted_items]
    tpot_stds = [item[1]['tpot_std'] for item in sorted_items]
    
    _make_empty_fig()
    
    # Plot both series with error bars
    plt.errorbar(
        gctx_sm_counts, tpot_means, yerr=tpot_stds, 
        marker=None, label='TPOT', linewidth=2, capsize=5
    )
    # plt.errorbar(
    #     mps_percs, prefill_means, yerr=prefill_stds, 
    #     marker=None, label='Prefill', linewidth=2, capsize=5
    # )
    
    _finalize_and_save_fig(output_path, xticks=gctx_sm_counts)

def plot_results(
        id: str, base_dir_data: str = BASE_DIR_DATA, 
        save: bool = False, base_dir_figures: str = BASE_DIR_FIGURES
    ):
    """Main function to process CSV files from multiple iterations and create averaged plot."""

    dir = os.path.join(base_dir_data, id)
    print(f"Processing experiment iterations in: {dir}")
    
    # Check if this is a single iteration (CSV files directly) or multiple iterations (subdirectories)
    csv_files_direct = glob.glob(os.path.join(dir, "*.csv"))
    subdirs = [d for d in os.listdir(dir) if os.path.isdir(os.path.join(dir, d))]
    
    if csv_files_direct and not subdirs:

        data_normalized = process_directory(dir)
        
        path_out = None
        if save:
            path_out = os.path.join(base_dir_figures, id + ".pdf")
            os.makedirs(os.path.dirname(path_out), exist_ok=True)

        create_plot(data_normalized, path_out)
        
    elif subdirs:

        print("Multiple iterations detected - processing subdirectories")
        averaged_data = get_averages_from_all_runs(dir)
        
        path_out = None
        if save:
            path_out = os.path.join(base_dir_figures, id + "_averaged.pdf")
            os.makedirs(os.path.dirname(path_out), exist_ok=True)

        create_plot_with_error_bars(averaged_data, path_out)
        
    else:
        raise ValueError(f"No CSV files or subdirectories found in {dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("id", help="id of results")
    parser.add_argument("--base-dir-data", default=BASE_DIR_DATA, help=f"default: {BASE_DIR_DATA}")
    parser.add_argument("-s", "--save", action="store_true", help="save figure as pdf")
    parser.add_argument("--base-dir-figure", default=BASE_DIR_FIGURES, help=f"default: {BASE_DIR_FIGURES}")
    
    args = parser.parse_args()
    plot_results(id=args.id, base_dir_data=args.base_dir_data, save=args.save)
