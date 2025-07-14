import mps_utils
import datetime
import os
import subprocess as sp
import argparse
import itertools

import arg_utils

base_dir = os.path.dirname(__file__)

DIR_OUT = f"{base_dir}/data/"
SCRIPT_LAUNCH = f"{base_dir}/launch_overlap.py"

def profile_overlap(
    gctx_sm_range,
    prompt_sizes: list[int],
    batch_sizes: list[int] = [1],
    dir_out: str = DIR_OUT,
    iterations: int = 1,
    label: str = None,
    inference_args: argparse.Namespace = None,
):
    id = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    id_extended = id if label is None else f"{label}_{id}"
    dir_out_session = os.path.join(dir_out, id_extended)

    for i in range(iterations):

        for batch_size, prompt_size, gctx_sm, split in itertools.product(batch_sizes, prompt_sizes, gctx_sm_range, [False, True]):

            print(f"BS: {batch_size}, PS: {prompt_size}, GCTX: {gctx_sm}")

            subdir_out = os.path.join(dir_out_session, str(i), f"B-{batch_size}_P-{prompt_size}_GCTX-{gctx_sm}")
            os.makedirs(os.path.dirname(subdir_out), exist_ok=True)

            cmd = [
                "python3", SCRIPT_LAUNCH,
                "-o", subdir_out,
                "--batch-size", str(batch_size),
                "--prompt-size", str(prompt_size),
            ]

            exclude_kw = []

            if gctx_sm == "full":
                exclude_kw += ["interference_config"]
            else:
                cmd += ["--gctx-sm", str(gctx_sm)]

            if split:
                cmd.append("--split")

            cmd += arg_utils.args_to_subprocess_list(inference_args, exclude=exclude_kw)

            sp.run(args=cmd, check=True,)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument("--sm-min", type=int, default=8, help="min gctx SMs")
    parser.add_argument("--sm-max", type=int, default=128, help="max gctx SMs")
    parser.add_argument("--sm-step", type=int, default=8, help="mps perc. step size")
    parser.add_argument("--prompt-sizes", type=int, nargs="+", default=[512, 4096, 16384])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    parser.add_argument("-o", "--dir-out", type=str, default=DIR_OUT, help=f"base fir for step timings")
    parser.add_argument("-i", "--iterations", type=int, default=1)
    parser.add_argument("-l", "--label", type=str, default=None, help="label for results")
    
    # add args for inference parameters
    arg_utils.add_llm_args(parser, exclude=[
        "--prompt-size", "--batch_size"
    ])

    args = parser.parse_args()

    gctx_sm_range = list(range(
        arg_utils.get_and_remove(args, "sm_min"), 
        arg_utils.get_and_remove(args, "sm_max") + 1, 
        arg_utils.get_and_remove(args, "sm_step")
    ))

    profile_overlap(
        gctx_sm_range=gctx_sm_range,
        prompt_sizes=arg_utils.get_and_remove(args, "prompt_sizes"),
        batch_sizes=arg_utils.get_and_remove(args, "batch_sizes"),
        dir_out=arg_utils.get_and_remove(args, "dir_out"),
        iterations=arg_utils.get_and_remove(args, "iterations"),
        label=arg_utils.get_and_remove(args, "label"),
        inference_args=args,
    )
