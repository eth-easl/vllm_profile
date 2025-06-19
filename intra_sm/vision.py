from dotenv import load_dotenv

# load HF_TOKEN from .env file
load_dotenv()

import argparse
import json
import numpy as np
import torch

from datasets import load_dataset
from transformers import AutoImageProcessor, ResNetForImageClassification
from vllm.interference.inter_funcs import kernel_name_dict

def run_resnet(num_iterations, inputs, model):
    s = torch.cuda.Stream()
    start_t = torch.cuda.Event(enable_timing=True)
    end_t = torch.cuda.Event(enable_timing=True)

    lats = []

    with torch.cuda.stream(s):
        with torch.no_grad():
            # actual inference iterations
            for i in range(num_iterations):
                start_t.record()
                logits = model(**inputs).logits
                predicted_label = logits.argmax(-1).item()
                end_t.record()
                end_t.synchronize()
                lats.append(start_t.elapsed_time(end_t))

    print(f"latencies {lats}")
    print(f"P95: {np.percentile(lats, 95)} ms")
    # model predicts one of the 1000 ImageNet classes
    # print(model.config.id2label[predicted_label])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interference_config_json", default=None, type=str, help="Interference Config file")
    parser.add_argument("--warmup", type=int, default=10, help="Number of warmup steps")
    parser.add_argument("--num_iterations", type=int, default=1, help="Number of inference iterations")
    args = parser.parse_args()
    
    # load dataset and model onto GPU
    dataset = load_dataset("huggingface/cats-image")
    image = dataset["test"]["image"][0]
    device = torch.device("cuda")

    processor = AutoImageProcessor.from_pretrained("microsoft/resnet-50")
    model = ResNetForImageClassification.from_pretrained("microsoft/resnet-50").to(device)
    inputs = processor(image, return_tensors="pt").to(device)
    
    # run warmup
    run_resnet(args.warmup, inputs, model)
    torch.cuda.synchronize()
    
    # start profiler
    torch.cuda.cudart().cudaProfilerStart()
    print(f"Running ResNet for {args.num_iterations} iterations...")

    # run interference if specified
    if args.interference_config_json:
        with open(args.interference_config_json, 'r') as f:
            inter_config_dict = json.load(f)
        init_args = inter_config_dict["init_args"]
        init_args["device"] = torch.device('cuda')
        run_args = inter_config_dict["run_args"]

        interference_class = kernel_name_dict[inter_config_dict["kernel_name"]]
        inter_kernel = interference_class(**init_args)
        inter_kernel.run(**run_args)

    run_resnet(args.num_iterations, inputs, model)

    torch.cuda.synchronize()