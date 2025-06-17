import mps
import datetime
import os
import subprocess as sp

base_dir = os.path.dirname(__file__)

DIR_OUT = f"{base_dir}/data/"
SCRIP_INFERENCE = f"{base_dir}/run_inference.py"

def profile_tpot_mps(
    mps_range,
    dir_out: str = DIR_OUT,
    iterations: int = 1,
):
    id = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    dir_out_session = os.path.join(dir_out, id)

    mps.start_mps()

    try:
        for i in range(iterations):
            for mps_perc in mps_range:

                print(f"[$$$] Running with MPS-Perc of {mps_perc}")
                os.environ['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'] = str(mps_perc)

                path_out = os.path.join(dir_out_session, str(i), f"{mps_perc}.csv")
                os.makedirs(os.path.basename(path_out), exist_ok=True)

                cmd = [
                    "python3", SCRIP_INFERENCE,
                    "--num-tokens", "100",
                    "-o", path_out,
                ]

                sp.run(args=cmd, check=True,)

    except sp.CalledProcessError as e:
        print(f"Inference failed: {e}")
    finally:
        mps.stop_mps()

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("--mps-min", type=int, default=5, help="min mps perc. (default: 5)")
    parser.add_argument("--mps-max", type=int, default=100, help="max mps perc. (default: 100)")
    parser.add_argument("--mps-step", type=int, default=5, help="mps perc. step size (default: 5)")
    parser.add_argument("-o", "--dir-out", type=str, default=DIR_OUT, help=f"base fir for step timings (default: {DIR_OUT})")
    parser.add_argument("-i", "--iterations", type=int, default=1)

    args = parser.parse_args()

    profile_tpot_mps(
        dir_out=args.dir_out,
        mps_range=list(range(args.mps_min, args.mps_max + 1, args.mps_step)),
        iterations=args.iterations,
    )
