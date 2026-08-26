import sys
import torch

from src.config import DEVICE


def check_environment():

    print("=" * 60)
    print("Environment Information")
    print("=" * 60)

    print(f"Python version      : {sys.version.split()[0]}")
    print(f"PyTorch version     : {torch.__version__}")
    print(f"CUDA available      : {torch.cuda.is_available()}")
    print(f"Selected device     : {DEVICE}")

    if torch.cuda.is_available():

        gpu_name = torch.cuda.get_device_name(0)

        gpu_properties = torch.cuda.get_device_properties(0)

        total_memory = (
            gpu_properties.total_memory / 1024**3
        )

        allocated_memory = (
            torch.cuda.memory_allocated(0) / 1024**3
        )

        reserved_memory = (
            torch.cuda.memory_reserved(0) / 1024**3
        )

        print()
        print("GPU Information")
        print("-" * 60)

        print(f"GPU name            : {gpu_name}")
        print(f"Total GPU memory    : {total_memory:.2f} GB")
        print(f"Allocated memory    : {allocated_memory:.2f} GB")
        print(f"Reserved memory     : {reserved_memory:.2f} GB")

    else:

        print()
        print("WARNING: CUDA is not available.")
        print("Training will run on CPU.")

    print("=" * 60)


if __name__ == "__main__":
    check_environment()