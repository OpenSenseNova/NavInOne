"""Serve the release checkpoint as an OpenAI-compatible vLLM endpoint."""

import argparse
from contextlib import nullcontext
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from navinone.paths import configure_caches, work_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/NavInOne-8B", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--batch-invariant", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable vLLM batch invariance (paper setting)")
    parser.add_argument("--reuse-compile-cache", action="store_true",
                        help="Reuse compiled GPU kernels across server launches")
    args = parser.parse_args()
    if not (args.model / "model.safetensors.index.json").is_file():
        parser.error(f"Checkpoint model index missing under {args.model}")
    configure_caches()
    # Keep vLLM's Unix socket paths short, even in a deeply nested checkout.
    os.environ.setdefault("VLLM_RPC_BASE_PATH", str(work_dir("outputs/.cache/ipc")))
    os.environ["VLLM_BATCH_INVARIANT"] = "1" if args.batch_invariant else "0"
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--host", "127.0.0.1", "--port", str(args.port), "--model", str(args.model),
        "--served-model-name", "navinone", "--trust-remote-code",
        "--tensor-parallel-size", str(args.tensor_parallel_size),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--max-model-len", "16384", "--max-num-seqs", "8",
        "--max-num-batched-tokens", "32768", "--limit-mm-per-prompt", '{"image": 80}',
        "--enable-prefix-caching", "--chat-template", "src/navinone/_runtime/llm/templates/internvl3.jinja",
    ]
    cache_scope = nullcontext() if args.reuse_compile_cache else tempfile.TemporaryDirectory(
        dir=work_dir("outputs/.cache"), prefix="compile-",
    )
    with cache_scope as cache:
        env = os.environ.copy()
        if cache is not None:
            # Isolate generated kernels while keeping the model-download cache.
            # The reference evaluation compiled kernels from scratch.
            for name, subdir in (
                ("CUDA_CACHE_PATH", "cuda"),
                ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                ("TRITON_CACHE_DIR", "triton"),
                ("VLLM_CACHE_ROOT", "vllm"),
            ):
                target = Path(cache).resolve() / subdir
                target.mkdir()
                env[name] = str(target)
        code = subprocess.call(cmd, env=env)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
