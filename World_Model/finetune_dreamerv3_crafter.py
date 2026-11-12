"""
Finetune DreamerV3 World Model on Crafter

This script finetunes the official DreamerV3 implementation from:
https://github.com/danijar/dreamerv3

Usage:
    # Train from scratch on Crafter (CUDA GPU):
    python finetune_dreamerv3_crafter.py

    # Train with GPU (CUDA):
    python finetune_dreamerv3_crafter.py --jax.platform=cuda

    # Finetune from a pretrained checkpoint:
    python finetune_dreamerv3_crafter.py --run.from_checkpoint=/path/to/checkpoint

    # Customize training steps and log directory:
    python finetune_dreamerv3_crafter.py --run.steps=500000 --logdir=./my_logdir

    # Use a smaller model for faster training:
    python finetune_dreamerv3_crafter.py --configs crafter size12m

    # Debug mode (faster, smaller batches):
    python finetune_dreamerv3_crafter.py --configs crafter debug

Key Configuration Options:
    --run.from_checkpoint   Path to checkpoint for finetuning
    --run.steps             Total training steps (default: 100,000)
    --run.train_ratio       Updates per environment step (default: 512)
    --logdir                Directory for logs and checkpoints
    --jax.platform          'cpu' or 'cuda' (default: cuda)
    --batch_size            Batch size for training (default: 16)
    --configs               Config presets to use (e.g., crafter, size12m, debug)
"""

import os
import sys
import pathlib

# Add DreamerV3 to path
SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
DREAMERV3_PATH = SCRIPT_DIR / "dreamerv3-main"
sys.path.insert(0, str(DREAMERV3_PATH))
sys.path.insert(0, str(DREAMERV3_PATH / "dreamerv3"))

# Set environment variables for JAX
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.8")


def print_banner():
    """Print the DreamerV3 banner."""
    print("=" * 60)
    print("  DreamerV3 Crafter Finetuning")
    print("  Official implementation from: github.com/danijar/dreamerv3")
    print("=" * 60)


def check_setup():
    """Verify that DreamerV3 and dependencies are properly installed."""
    errors = []

    # Check DreamerV3 path exists
    if not DREAMERV3_PATH.exists():
        errors.append(f"DreamerV3 not found at: {DREAMERV3_PATH}")

    # Check required modules
    try:
        import jax
        print(f"JAX version: {jax.__version__}")
        print(f"JAX devices: {jax.devices()}")
    except ImportError as e:
        errors.append(f"JAX import failed: {e}")

    try:
        import crafter
        print(f"Crafter: installed")
    except ImportError as e:
        errors.append(f"Crafter import failed: {e}")

    try:
        import elements
        import ninjax
        print(f"DreamerV3 deps: OK")
    except ImportError as e:
        errors.append(f"DreamerV3 dependencies failed: {e}")

    if errors:
        print("\nSetup errors found:")
        for err in errors:
            print(f"  - {err}")
        print("\nPlease install missing dependencies:")
        print("  pip install -r requirements_dreamerv3.txt")
        sys.exit(1)

    print("Setup check: OK")
    print("-" * 60)


def main():
    """Main entry point for finetuning DreamerV3 on Crafter."""
    print_banner()

    # Quick check for --help
    if "--help" in sys.argv or "-h" in sys.argv:
        print(__doc__)
        print("\nFor full DreamerV3 options, see dreamerv3-main/dreamerv3/configs.yaml")
        sys.exit(0)

    # Verify setup
    check_setup()

    # Import DreamerV3 modules
    from dreamerv3 import main as dreamerv3_main

    # Default arguments for Crafter finetuning
    # These follow the recommended settings from the DreamerV3 paper
    defaults = {
        "--configs": "crafter",
        "--logdir": str(SCRIPT_DIR / "logdir" / "crafter_finetune" / "{timestamp}"),
        "--run.steps": "100000",
        "--run.train_ratio": "512",
        "--run.envs": "1",
        "--batch_size": "16",
        "--batch_length": "64",
        "--jax.platform": "cuda",
        "--run.log_every": "60",
        "--run.save_every": "300",
    }

    # Parse command line to find provided keys
    argv = sys.argv[1:]
    provided_keys = set()

    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg.startswith("--"):
            key = arg.split("=")[0]
            provided_keys.add(key)
        i += 1

    # Build final argument list: user args + defaults for non-provided keys
    final_args = list(argv)

    for key, value in defaults.items():
        if key not in provided_keys:
            final_args.append(f"{key}={value}")

    effective = dict(defaults)
    for index, arg in enumerate(argv):
        if arg.startswith("--"):
            key, sep, value = arg.partition("=")
            if not sep and index + 1 < len(argv):
                value = argv[index + 1]
            effective[key] = value
    print(f"Log directory: {effective['--logdir']}")
    print(f"Training steps: {effective['--run.steps']}")
    print(f"Platform: {effective['--jax.platform']}")

    # Check for finetuning checkpoint
    for arg in final_args:
        if arg.startswith("--run.from_checkpoint"):
            checkpoint = arg.split("=")[1] if "=" in arg else "provided"
            print(f"Finetuning from: {checkpoint}")
            break
    else:
        print("Training mode: from scratch")

    print("=" * 60)
    print("Starting training...")
    print("Press Ctrl+C to stop training (checkpoints are saved periodically)")
    print("=" * 60)

    # Run DreamerV3 training
    dreamerv3_main.main(final_args)


if __name__ == "__main__":
    main()
