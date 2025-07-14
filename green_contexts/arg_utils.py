import argparse
import os

def add_llm_args(
        parser: argparse.ArgumentParser,
        exclude: list[str] = [],
    ):
    """Add all inference-related arguments to the given parser."""

    args_to_add = [
        ("--model", {"type": str, "default": "llama", "help": "model to run"}),
        ("--num-tokens", {"type": int, "default": 100, "help": "Number of tokens to generate"}),
        ("--prompt-size", {"type": int, "default": 1000, "help": "Number of tokens in the prompt"}),
        ("--batch-size", {"type": int, "default": 1, "help": "Batch size used for serving"}),
        ("--num-warmup", {"type": int, "default": 2, "help": "Number of warmup steps"}),
        (("-v", "--verbose"), {"action": "store_true"}),
        ("--hf-offline", {"action": "store_true", "help": "don't connect to HF (use cached models)"}),
    ]

    for arg_names, kwargs in args_to_add:

        if not isinstance(arg_names, tuple):
            arg_names = (arg_names, )

        should_exclude = any(name in exclude for name in arg_names)
        
        if not should_exclude:
            parser.add_argument(*arg_names, **kwargs)

    return parser

def create_llm_parser():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    return add_llm_args(parser)

def add_interference_args(parser: argparse.ArgumentParser):
    parser.add_argument("--interference-config", type=str, default=None, help="path of interference config")
    parser.add_argument("--interference-tb", type=int, default=None, help="number of thread blocks of interference kernel")

def has_interference(args: argparse.Namespace):

    path_config = vars(args).get("interference_config", None)

    if path_config is not None:

        if not os.path.isfile(path_config):
            raise ValueError(f"Path '{path_config}' does not point to a valid config")

        tb = vars(args).get("interference_tb", None)
        if tb is not None and tb == 0:
            raise ValueError(f"Interference with 0 TB will have no effect")
    
        if vars(args).get("gctx_sm", None) is None:
            raise ValueError(f"GCTX SM count has to be specified for interference")

    return path_config is not None

def apply_vllm_verbose(args: argparse.Namespace):
    if vars(args).get("verbose", False):
        os.environ["VLLM_LOGGING_LEVEL"] = "DEBUG"

def args_to_subprocess_list(args, exclude=None):
    """Convert argparse Namespace to list of command line arguments.
    
    Args:
        args: argparse.Namespace object
        exclude: list of argument names to exclude from conversion
    
    Returns:
        list of strings suitable for subprocess call
    """

    if args is None:
        return []

    if exclude is None:
        exclude = []
    
    cmd_args = []
    for key, value in vars(args).items():
        if key in exclude or value is None:
            continue
            
        # Convert underscore to dash for command line
        arg_name = f"--{key.replace('_', '-')}"
        
        # Handle boolean flags
        if isinstance(value, bool):
            if value:
                cmd_args.append(arg_name)
        else:
            cmd_args.extend([arg_name, str(value)])
    
    return cmd_args

def get_and_remove(args: argparse.Namespace, key: str):
    value = vars(args).get(key)
    delattr(args, key)
    return value

def write_csv(file, line_contents: list):
    file.write(",".join(map(lambda e: str(e), line_contents)) + "\n")

def write_all_settings(path: str, args: argparse.Namespace):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as file_out:
        write_csv(file_out, ["key", "value"])
        for k, v in vars(args).items():
            write_csv(file_out, [k, v])
