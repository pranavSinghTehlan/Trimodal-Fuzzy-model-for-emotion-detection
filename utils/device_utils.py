"""Device and GPU utility functions for PyTorch."""

import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility across all libraries. RUN_SEED, if set, overrides the argument."""
    seed = int(os.environ.get("RUN_SEED", seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(preference: str = "cuda") -> torch.device:
    """
    Get the preferred PyTorch device.
    Falls back to CPU gracefully if CUDA is requested but not available.
    """
    if preference == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    return device


def print_gpu_info() -> dict:
    """Print and return diagnostic information about CUDA/GPU status."""
    info = {
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    
    if torch.cuda.is_available():
        device_idx = torch.cuda.current_device()
        info["current_device"] = device_idx
        info["device_name"] = torch.cuda.get_device_name(device_idx)
        info["capability"] = torch.cuda.get_device_capability(device_idx)
        
        props = torch.cuda.get_device_properties(device_idx)
        total_memory_gb = props.total_memory / (1024 ** 3)
        info["total_memory_gb"] = round(total_memory_gb, 2)
        
        allocated = torch.cuda.memory_allocated(device_idx) / (1024 ** 2)
        cached = torch.cuda.memory_reserved(device_idx) / (1024 ** 2)
        info["allocated_mb"] = round(allocated, 2)
        info["cached_mb"] = round(cached, 2)
        
        print("=" * 60)
        print("  CUDA GPU Acceleration Enabled")
        print(f"  Device Name:       {info['device_name']}")
        print(f"  Compute Cap:       {info['capability'][0]}.{info['capability'][1]}")
        print(f"  Total VRAM:        {info['total_memory_gb']} GB")
        print(f"  PyTorch Version:   {torch.__version__}")
        print("=" * 60)
    else:
        print("=" * 60)
        print("  CUDA is NOT available. Running on CPU.")
        print(f"  PyTorch Version:   {torch.__version__}")
        print("=" * 60)
        
    return info


def log_memory_usage() -> None:
    """Log current GPU memory allocation if CUDA is available."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / (1024 ** 2)
        reserved = torch.cuda.memory_reserved() / (1024 ** 2)
        print(f"[GPU Memory] Allocated: {allocated:.1f} MB | Reserved: {reserved:.1f} MB")
