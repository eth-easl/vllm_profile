import mps_utils
import datetime
import os
import subprocess as sp
import argparse

import arg_utils

base_dir = os.path.dirname(__file__)

DIR_OUT = f"{base_dir}/data/"
SCRIP_INFERENCE = f"{base_dir}/launch_micro.py"

def profile_tpot_gctx(
    gctx_sm_range,
    dir_out: str = DIR_OUT,
    iterations: int = 1,
    label: str = None,
    inference_args: argparse.Namespace = None,
):
    id = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    id_extended = id if label is None else f"{label}_{id}"
    dir_out_session = os.path.join(dir_out, id_extended)

    for i in range(iterations):

        for gctx_sm in gctx_sm_range:

            print(f"[$$$] Running with GCTX-SM of {gctx_sm}")

            path_out = os.path.join(dir_out_session, str(i), f"{gctx_sm}.csv")
            os.makedirs(os.path.dirname(path_out), exist_ok=True)

            cmd = [
                "python3", SCRIP_INFERENCE,
                "-o", path_out,
            ]

            exclude_kw = []

            if gctx_sm == "full":
                exclude_kw += ["interference_config"]
            else:
                cmd += ["--gctx-sm", str(gctx_sm)]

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
    parser.add_argument("-o", "--dir-out", type=str, default=DIR_OUT, help=f"base fir for step timings")
    parser.add_argument("-i", "--iterations", type=int, default=1)
    parser.add_argument("-l", "--label", type=str, default=None, help="label for results")
    
    # add args for inference parameters
    arg_utils.add_inference_args(parser)

    args = parser.parse_args()

    gctx_sm_range = ["full"] + list(range(
        arg_utils.get_and_remove(args, "sm_min"), 
        arg_utils.get_and_remove(args, "sm_max") + 1, 
        arg_utils.get_and_remove(args, "sm_step")
    ))

    profile_tpot_gctx(
        dir_out=arg_utils.get_and_remove(args, "dir_out"),
        gctx_sm_range=gctx_sm_range,
        iterations=arg_utils.get_and_remove(args, "iterations"),
        label=arg_utils.get_and_remove(args, "label"),
        inference_args=args,
    )
