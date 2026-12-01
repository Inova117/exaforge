"""EXAFORGE — Autonomous Recursive Discovery Engine & Production Runtime."""

from exaforge.runtime.accelerator import accelerate
from exaforge.runtime.hf_accelerator import accelerate_hf

__version__ = "2.0.0"

__all__ = ["accelerate", "accelerate_hf", "__version__"]
