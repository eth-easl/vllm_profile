import mps_utils
import datetime
import os
import subprocess as sp
import argparse

import arg_utils

base_dir = os.path.dirname(__file__)

DIR_OUT = f"{base_dir}/data/"
SCRIP_INFERENCE = f"{base_dir}/launch.py"

def profile_tpot_mps(
    mps_range,
    dir_out: str = DIR_OUT,
    iterations: int = 1,
    label: str = None,
    inference_args: argparse.Namespace = None,
):
    id = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    id_extended = id if label is None else f"{label}_{id}"
    dir_out_session = os.path.join(dir_out, id_extended)

    mps_utils.start_mps()

    try:
        for i in range(iterations):
            for mps_perc in mps_range:

                print(f"[$$$] Running with MPS-Perc of {mps_perc}")

                path_out = os.path.join(dir_out_session, str(i), f"{mps_perc}.csv")
                os.makedirs(os.path.dirname(path_out), exist_ok=True)

                cmd = [
                    "python3", SCRIP_INFERENCE,
                    "-o", path_out,
                    "--mps-llm", str(mps_perc),
                    "--mps-interference", str(100 - mps_perc),
                ]

                cmd += arg_utils.args_to_subprocess_list(inference_args)

                sp.run(args=cmd, check=True,)

    except sp.CalledProcessError as e:
        print(f"Inference failed: {e}")
    finally:
        mps_utils.stop_mps()

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("--mps-min", type=int, default=5, help="min mps perc. (default: 5)")
    parser.add_argument("--mps-max", type=int, default=100, help="max mps perc. (default: 100)")
    parser.add_argument("--mps-step", type=int, default=5, help="mps perc. step size (default: 5)")
    parser.add_argument("-o", "--dir-out", type=str, default=DIR_OUT, help=f"base fir for step timings (default: {DIR_OUT})")
    parser.add_argument("-i", "--iterations", type=int, default=1)
    parser.add_argument("-l", "--label", type=str, default=None, help="label for results")
    
    # add args for inference parameters
    arg_utils.add_inference_args(parser)

    args = parser.parse_args()

    profile_tpot_mps(
        dir_out=arg_utils.get_and_remove(args, "dir_out"),
        mps_range=list(range(
            arg_utils.get_and_remove(args, "mps_min"), 
            arg_utils.get_and_remove(args, "mps_max") + 1, 
            arg_utils.get_and_remove(args, "mps_step")
        )),
        iterations=arg_utils.get_and_remove(args, "iterations"),
        label=arg_utils.get_and_remove(args, "label"),
        inference_args=args,
    )
