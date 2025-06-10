import argparse
import math
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import sqlite3

from typing import Tuple

KERNEL_NAME="Name"
START="Start (ms)"
END="End (ms)"
DURATION="Duration (ms)"
SLOWDOWN="Slowdown"
SMEM_CONF="sharedMemoryExecuted"
DYNAMIC_SMEM="dynamicSharedMemory"
STATIC_SMEM="staticSharedMemory"
GRID_X="gridX"
GRID_Y="gridY"
GRID_Z="gridZ"
BLOCK_X="blockX"
BLOCK_Y="blockY"
BLOCK_Z="blockZ"
REGS="registersPerThread"
REGS_OCC="regs_occ"
SMEM_OCC="smem_occ"
WARP_OCC="warp_occ"
WAVES_PER_SM="waves_per_sm"

# GPU device properties
device_props = {
    "rtx3090": {
        "driver_smem_per_block": 1024,
        "max_regs_per_block": 65536,
        "max_threads_per_block": 1536,
        "max_blocks_per_sm": 16,
        "regs_granularity_per_warp": 256,
        "smem_allocation_unit_size": 128,  # in bytes
        "warp_allocation_granularity": 4,
        "num_sms": 82,  # number of SMs in the GPU
    },
    "h100": {
        "driver_smem_per_block": 1024,
        "max_regs_per_block": 65536,
        "max_threads_per_block": 2048,
        "max_blocks_per_sm": 32,
        "regs_granularity_per_warp": 256,
        "smem_allocation_unit_size": 128,  # in bytes
        "warp_allocation_granularity": 4,
        "num_sms": 132,  # number of SMs in the GPU
    }
}

kernels_to_exclude = [
    "CUDA memset",
    "CUDA memcpy",
]

interference_kernels = [
    "mul_fp32_ilp4",
    "fma_fp32_ilp1",
    "fma_fp32_ilp2",
    "fma_fp32_ilp3",
    "fma_fp32_ilp4",
    "interf_copy_kernel",
    "sleep_kernel",
]

metrics = {
    'l2_hit_rate': 'lts__t_sector_hit_rate.pct [%]',
    'l1_hit_rate': 'l1tex__t_sector_hit_rate.pct [%]',
    'ipc': 'sm__inst_issued.avg.per_cycle_active [inst/cycle]',
    'sm_throughput': 'sm__throughput.avg.pct_of_peak_sustained_elapsed [%]',
    'dram_throughput': 'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed [%]',
    'waves_per_sm': 'launch__waves_per_multiprocessor',
}

def read_ncu(ncu_profile: str) -> pd.DataFrame:
    df = pd.read_csv(ncu_profile)
    metrics_df = df.pivot_table(
        index=["ID", "Kernel Name"],
        columns="Metric Name",
        values="Metric Value",
        aggfunc="first"
    ).reset_index().drop(columns=["ID"])
    return metrics_df


def read_and_preprocess_nsys(nsys_trace: str) -> pd.DataFrame:
    """
    We read the nsys trace from its sqlite format since it is the only export format
    that appears to contain the shared memory configuration as set by the driver
    
    The table schemas can be found here
    https://docs.nvidia.com/drive/drive-os-5.2.3.0L/nsight-systems/nsys-exporter/exported_data.html
    """

    conn = sqlite3.connect(nsys_trace)
    df = pd.read_sql("""
        SELECT * FROM
        CUPTI_ACTIVITY_KIND_KERNEL kernel_events
        LEFT JOIN StringIds kernel_names ON kernel_events.demangledName = kernel_names.id;
    """, conn)
    
    df[KERNEL_NAME] = df["value"]
    df[START] = df["start"] / 1e6 # convert to ms
    df[END] = df["end"] / 1e6 # convert to ms
    df[DURATION] = df[END] - df[START]
    
    # TODO: exclude kernels whose runtime is too small
    
    return df

def calculate_slowdown(iso_df: pd.DataFrame, coloc_df: pd.DataFrame) -> pd.DataFrame:
    assert set(iso_df[KERNEL_NAME]) == set(coloc_df[KERNEL_NAME]), "Expected the same kernels in both dataframes"
    slowdown_df = coloc_df.set_index(KERNEL_NAME)[DURATION] / iso_df.set_index(KERNEL_NAME)[DURATION]
    return slowdown_df


def separate_interference_kernel(coloc_df: pd.DataFrame) -> Tuple[dict, pd.DataFrame]:
    mask = coloc_df[KERNEL_NAME].apply(lambda x: any(ik in x for ik in interference_kernels))
    interf_df = coloc_df[mask]
    interf_kernel = interf_df.iloc[0,:].to_dict()
    assert len(interf_df) == 1, "Expecting exactly one interference kernel"
    
    coloc_df = coloc_df[~mask]
    coloc_df = coloc_df.reset_index(drop=True)

    return interf_kernel, coloc_df


def get_shared_mem_occs(
    iso_df: pd.DataFrame,
    coloc_df: pd.DataFrame,
    interf_kernel: dict,
    driver_smem_per_block: int,
    smem_allocation_unit_size: int
) -> Tuple[pd.Series, pd.Series]:

    # remaining shared memory per SM when interference kernel is already running
    # assuming 1 interference block per SM
    smem_per_sm_left = interf_kernel[SMEM_CONF] - interf_kernel[STATIC_SMEM] - interf_kernel[DYNAMIC_SMEM] - driver_smem_per_block

    def calculate_smem_occ(row, available_smem) -> int:
        # shared memory allocation granularity is typically 128 bytes
        smem_per_block = math.ceil((row[STATIC_SMEM] + row[DYNAMIC_SMEM] + driver_smem_per_block) / smem_allocation_unit_size) * smem_allocation_unit_size
        return available_smem // smem_per_block
    
    iso_df[SMEM_OCC] = iso_df.apply(lambda x: calculate_smem_occ(x, x[SMEM_CONF]), axis=1)
    coloc_df[SMEM_OCC] = coloc_df.apply(lambda x: calculate_smem_occ(x, min(x[SMEM_CONF], smem_per_sm_left)), axis=1)
    
    return iso_df, coloc_df


def get_register_occs(
    iso_df: pd.DataFrame,
    coloc_df: pd.DataFrame,
    interf_kernel: dict,
    max_regs_per_block: int,
    regs_granularity_per_warp: int
) -> Tuple[pd.Series, pd.Series]:
    
    # remaining regs on the SM when interference kernel is already running
    # assuming one interference block per SM
    ik_regs_per_block = interf_kernel[BLOCK_X] * interf_kernel[BLOCK_Y] * interf_kernel[BLOCK_Z] * interf_kernel[REGS]
    regs_per_sm_left = max_regs_per_block - ik_regs_per_block
    
    def calculate_reg_occ(row, available_regs: int) -> int:
        # registers allocation granularity is typically 256 per warp
        regs_per_warp = math.ceil(32 * row[REGS] / regs_granularity_per_warp) * regs_granularity_per_warp
        regs_per_block = math.ceil(row[BLOCK_X] * row[BLOCK_Y] * row[BLOCK_Z] / 32) * regs_per_warp
        return available_regs // regs_per_block
    
    iso_df[REGS_OCC] = iso_df.apply(lambda x: calculate_reg_occ(x, max_regs_per_block), axis=1)
    coloc_df[REGS_OCC] = coloc_df.apply(lambda x: calculate_reg_occ(x, regs_per_sm_left), axis=1)
    
    return iso_df, coloc_df


def get_warp_occs(
    iso_df: pd.DataFrame,
    coloc_df: pd.DataFrame,
    interf_kernel: dict,
    max_threads_per_sm: int,
    warp_allocation_granularity: int
) -> Tuple[pd.Series, pd.Series]:
    
    # remaining threads on the SM when interference kernel is already running
    # assuming one interference block per SM
    ik_threads_per_block = interf_kernel[BLOCK_X] * interf_kernel[BLOCK_Y] * interf_kernel[BLOCK_Z]
    ik_threads_per_block = math.ceil(ik_threads_per_block / 32) * 32  # round up to full warp
    ik_threads_per_block = math.ceil(ik_threads_per_block / warp_allocation_granularity) * warp_allocation_granularity  # typically allocated at granularity of 32 or 64 threads
    threads_per_sm_left = max_threads_per_sm - ik_threads_per_block
    
    def calculate_warp_occ(row, available_threads: int) -> int:
        threads_per_block = math.ceil(row[BLOCK_X] * row[BLOCK_Y] * row[BLOCK_Z] / 32) * 32
        threads_per_block = math.ceil(threads_per_block / warp_allocation_granularity) * warp_allocation_granularity
        return available_threads // threads_per_block

    iso_df[WARP_OCC] = iso_df.apply(lambda x: calculate_warp_occ(x, max_threads_per_sm), axis=1)
    coloc_df[WARP_OCC] = coloc_df.apply(lambda x: calculate_warp_occ(x, threads_per_sm_left), axis=1)

    return iso_df, coloc_df


def calculate_waves_per_sm(iso_df: pd.DataFrame, coloc_df: pd.DataFrame, interf_kernel: dict, gpu: str) -> Tuple[pd.Series, pd.Series]:
    """
    calculate by how much the waves per SM increases for each kernel in the workload
    caused by colocating it to the interference kernel
    """
    regs_lim = device_props[gpu]["max_regs_per_block"]
    smem_lim = device_props[gpu]["driver_smem_per_block"]
    threads_lim = device_props[gpu]["max_threads_per_block"]
    block_lim = device_props[gpu]["max_blocks_per_sm"]
    reg_allocation_granularity = device_props[gpu]["regs_granularity_per_warp"]
    smem_allocation_unit_size = device_props[gpu]["smem_allocation_unit_size"]
    warp_allocation_granularity = device_props[gpu]["warp_allocation_granularity"]
    num_sms = device_props[gpu]["num_sms"]

    iso_df, coloc_df = get_register_occs(iso_df, coloc_df, interf_kernel, regs_lim, reg_allocation_granularity)
    iso_df, coloc_df = get_shared_mem_occs(iso_df, coloc_df, interf_kernel, smem_lim, smem_allocation_unit_size)
    iso_df, coloc_df = get_warp_occs(iso_df, coloc_df, interf_kernel, threads_lim, warp_allocation_granularity)

    def calculate_waves_per_sm(row):
        # divide total number of blocks by the minimum of the occupancy limits
        return math.ceil(row[GRID_X] * row[GRID_Y] * row[GRID_Z] / num_sms / min(row[REGS_OCC], row[SMEM_OCC], row[WARP_OCC], block_lim))

    iso_df[WAVES_PER_SM] = iso_df.apply(calculate_waves_per_sm, axis=1)
    coloc_df[WAVES_PER_SM] = coloc_df.apply(calculate_waves_per_sm, axis=1)

    # return waves per SM
    return iso_df[WAVES_PER_SM], coloc_df[WAVES_PER_SM]