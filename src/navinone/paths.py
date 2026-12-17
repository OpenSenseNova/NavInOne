"""Working-directory-relative paths for release entry points."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def work_dir(path: str | Path, *, create: bool = True) -> Path:
    """Keep run outputs and caches under this checkout's outputs/ tree."""
    relative = Path(path)
    root = Path.cwd()
    outputs = root / "outputs"
    if relative.is_absolute() or not relative.is_relative_to("outputs"):
        raise ValueError(f"Expected a path under outputs/: {path}")
    if outputs.resolve() != outputs or not (root / relative).resolve().is_relative_to(outputs):
        raise ValueError(f"Output path leaves this checkout: {path}")
    if create:
        relative.mkdir(parents=True, exist_ok=True)
    return relative


def configure_caches() -> None:
    """Avoid using input checkouts or datasets as locations for runtime state."""
    cache = work_dir("outputs/.cache")
    for name, child in {
        "HF_HOME": "huggingface", "HF_DATASETS_CACHE": "datasets", "TORCH_HOME": "torch",
        "XDG_CACHE_HOME": "xdg", "TRITON_CACHE_DIR": "triton", "VLLM_CACHE_ROOT": "vllm",
        "TMPDIR": "tmp", "PYTHONPYCACHEPREFIX": "pycache",
        "TORCH_EXTENSIONS_DIR": "torch-extensions", "VLLM_CONFIG_ROOT": "vllm-config",
        "FLASHINFER_WORKSPACE_BASE": "flashinfer", "TVM_FFI_CACHE_DIR": "tvm-ffi",
        "MPLCONFIGDIR": "matplotlib",
        "TORCHINDUCTOR_CACHE_DIR": "torchinductor", "CUDA_CACHE_PATH": "cuda",
    }.items():
        target = work_dir(cache / child)
        os.environ[name] = str(target.resolve())
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tempfile.tempdir = os.environ["TMPDIR"]
