import os
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from collections import defaultdict
import glob
import re

base_dir = os.path.dirname(__file__)
BASE_DIR_DATA = f"{base_dir}/data-overlap"
BASE_DIR_FIGURES = f"{base_dir}/figures"
GCTX_TOTAL = 132


def plot_overlap(id: str, base_dir_data: str = BASE_DIR_DATA, save: bool = False, base_dir_figure: str = BASE_DIR_FIGURES):
    """
    Create separate plots for TTFT and TPOT, with subplots for each B/P configuration 
    comparing split and overlap modes across different GCTX values.
    """

    # NOTE: currently only supporting a single iteration
    data_path = os.path.join(base_dir_data, id, "0")
    
    if not os.path.exists(data_path):
        print(f"Error: Data path {data_path} does not exist")
        return
    
    # Collect all configuration directories
    config_dirs = [d for d in os.listdir(data_path) if d.startswith('B-')]
    
    if not config_dirs:
        print(f"Error: No configuration directories found in {data_path}")
        return
    
    # Parse configuration names and organize data
    data = defaultdict(lambda: defaultdict(dict))
    
    for config_dir in config_dirs:
        # Parse B, P, and GCTX values from directory name
        match = re.match(r'B-(\d+)_P-(\d+)_GCTX-(\d+)', config_dir)
        if not match:
            print(f"Warning: Directory name '{config_dir}' does not match pattern for extracting config")
            continue
            
        b_val, p_val, gctx_val = match.groups()
        b_val, p_val, gctx_val = int(b_val), int(p_val), int(gctx_val)
        
        summary_path = os.path.join(data_path, config_dir, "summary.csv")
        if not os.path.exists(summary_path):
            print(f"Warning: Can't find summary file at '{summary_path}'")
            continue
            
        df = pd.read_csv(summary_path)
        
        # Extract TTFT and TPOT values for split and overlap modes
        for _, row in df.iterrows():
            mode = row['mode']
            metric_type = row['type']
            value = row['value']
            
            if metric_type == 'prefill-ttft':
                data[(b_val, p_val)][gctx_val][f'{mode}_ttft'] = value
            elif metric_type == 'decode-tpot':
                data[(b_val, p_val)][gctx_val][f'{mode}_tpot'] = value
    
    # Create subplots for TTFT and TPOT separately
    bp_configs = sorted(data.keys())
    n_configs = len(bp_configs)
    
    if n_configs == 0:
        print("Error: No valid data found")
        return
    
    n_cols = min(3, n_configs)
    n_rows = (n_configs + n_cols - 1) // n_cols
    
    fig_ttft, axes_ttft = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    fig_tpot, axes_tpot = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    
    # may be single subplot
    if n_configs == 1:
        axes_ttft = [axes_ttft]
        axes_tpot = [axes_tpot]
    elif n_rows == 1:
        axes_ttft = axes_ttft.reshape(1, -1)
        axes_tpot = axes_tpot.reshape(1, -1)
    
    axes_ttft_flat = axes_ttft.flatten()
    axes_tpot_flat = axes_tpot.flatten()
    
    colors = {'split': '#1f77b4', 'overlap': '#ff7f0e'}
    
    for idx, (b_val, p_val) in enumerate(bp_configs):
        ax_ttft = axes_ttft_flat[idx]
        ax_tpot = axes_tpot_flat[idx]
        
        config_data = data[(b_val, p_val)]
        gctx_values = sorted(config_data.keys())
        gctx_compl_values = list(map(lambda v: GCTX_TOTAL - v, gctx_values))
        
        if not gctx_values:
            continue
        
        x = np.arange(len(gctx_values))
        width = 0.35
        
        split_ttft = [config_data[gctx].get('split_ttft', 0) for gctx in gctx_values]
        split_tpot = [config_data[gctx].get('split_tpot', 0) for gctx in gctx_values]
        overlap_ttft = [config_data[gctx].get('overlap_ttft', 0) for gctx in gctx_values]
        overlap_tpot = [config_data[gctx].get('overlap_tpot', 0) for gctx in gctx_values]
        
        # TTFT
        ax_ttft.bar(x - width/2, split_ttft, width, label='Split', color=colors['split'], alpha=0.8)
        ax_ttft.bar(x + width/2, overlap_ttft, width, label='Overlap', color=colors['overlap'], alpha=0.8)
        
        # TPOT
        ax_tpot.bar(x - width/2, split_tpot, width, label='Split', color=colors['split'], alpha=0.8)
        ax_tpot.bar(x + width/2, overlap_tpot, width, label='Overlap', color=colors['overlap'], alpha=0.8)
    
        for plot in [ax_ttft, ax_tpot]:
            
            plot.set_xlabel('GCTX #SM')
            plot.set_title(f'B={b_val}, P={p_val}')
            plot.set_xticks(x)
            plot.legend()
            plot.grid(True, alpha=0.3)
    
        # Set specific y-axis labels for each plot type
        ax_ttft.set_ylabel('TTFT (ms)')
        ax_tpot.set_ylabel('TPOT (ms)')
        
        ax_tpot.set_xticklabels(gctx_values)
        ax_ttft.set_xticklabels(gctx_compl_values)

    # Hide unused subplots
    for idx in range(n_configs, len(axes_ttft_flat)):
        axes_ttft_flat[idx].set_visible(False)
        axes_tpot_flat[idx].set_visible(False)
    
    # Adjust layout and add titles
    fig_ttft.suptitle(f'TTFT Comparison ({id})', fontsize=16)
    fig_ttft.tight_layout()
    
    fig_tpot.suptitle(f'TPOT Comparison ({id})', fontsize=16)
    fig_tpot.tight_layout()
    
    if save:
        if not os.path.exists(base_dir_figure):
            os.makedirs(base_dir_figure)
        
        # Save both figures
        ttft_save_path = os.path.join(base_dir_figure, f'{id}_ttft.png')
        tpot_save_path = os.path.join(base_dir_figure, f'{id}_tpot.png')
        
        fig_ttft.savefig(ttft_save_path, bbox_inches='tight', dpi=300, format="png")
        fig_tpot.savefig(tpot_save_path, bbox_inches='tight', dpi=300, format="png")
        
        print(f"TTFT figure saved to {ttft_save_path}")
        print(f"TPOT figure saved to {tpot_save_path}")
    
    plt.show()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("id", help="id of results")
    parser.add_argument("--base-dir-data", default=BASE_DIR_DATA)
    parser.add_argument("-s", "--save", action="store_true", help="save figure as pdf")
    parser.add_argument("--base-dir-figure", default=BASE_DIR_FIGURES)
    
    args = parser.parse_args()
    plot_overlap(id=args.id, base_dir_data=args.base_dir_data, save=args.save, base_dir_figure=args.base_dir_figure)
