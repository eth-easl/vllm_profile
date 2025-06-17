import argparse

def add_inference_args(parser):
    """Add all inference-related arguments to the given parser."""
    parser.add_argument("--model", type=str, default="llama", help="model to run")
    parser.add_argument("--num-tokens", type=int, default=5, help="Number of tokens to generate")
    parser.add_argument("--prompt-size", type=int, default=1000, help="Number of tokens in the prompt")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size used for serving")
    parser.add_argument("--num-warmup", type=int, default=2, help="Number of warmup steps")
    return parser

def create_inference_parser():
    parser = argparse.ArgumentParser()
    return add_inference_args(parser)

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
