#!/usr/bin/env python3
"""GLM-4 entry point using the prebuilt Megatron Core dataset helper."""
import runpy
import sys
from pathlib import Path

# The installed Megatron Core wheel includes this compiled extension but omits
# the Makefile that initialize._compile_dependencies() tries to invoke.
from megatron.core.datasets import helpers_cpp
import megatron.core.datasets.utils as dataset_utils
required = ("build_sample_idx_int32", "build_sample_idx_int64", "build_blending_indices")
missing = [name for name in required if not hasattr(helpers_cpp, name)]
if missing:
    raise RuntimeError(f"installed Megatron Core helper is incomplete: {missing}")
dataset_utils.compile_helpers = lambda: None
print("Using prebuilt Megatron Core dataset helper; skipped missing wheel Makefile", flush=True)

code_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(code_root))
runpy.run_path(str(code_root / "pretrain_gpt.py"), run_name="__main__")
