import argparse
import json
import torch
from vllm.interference.inter_funcs import kernel_name_dict, GlobalData

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel_config", type=str, required=True, help="Interference kernel to run")
    args = parser.parse_args()

    with open(args.kernel_config, 'r') as f:
        kernel_config = json.load(f)
    init_args = kernel_config["init_args"]
    run_args = kernel_config["run_args"]
    
    data = GlobalData(init_args['shared_lib'], False)
    init_args["global_data"] = data
    init_args["idx"] = 1
    init_args.pop("use_gcontexts")

    interf_kernel_class = kernel_name_dict[kernel_config["kernel_name"]]
    interf_kernel = interf_kernel_class(**init_args)
    interf_kernel.run(**run_args)

    torch.cuda.synchronize()