# Environment setup

Training and evaluation use separate Python environments. Both require Linux x86-64, Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), and an NVIDIA GPU with a compatible driver.

| Component | Training and data generation | Evaluation and serving |
| --- | --- | --- |
| Virtual environment | `.venv/navinone-train` | `.venv/navinone-eval` |
| Python | 3.10.20 | 3.11.15 |
| PyTorch | 2.5.1+cu121 | 2.11.0 |
| CUDA runtime | 12.1 | 13.0 |
| Habitat-Sim | 0.3.1 | 0.3.0 |
| Python dependencies | [requirements-train.txt](../env/requirements-train.txt) | [requirements-eval.txt](../env/requirements-eval.txt) |

Habitat-Sim requires a C++ compiler, CMake 3.x, and development libraries for EGL/OpenGL, JPEG, and zlib.

**Ubuntu 24.04**

```bash
sudo apt-get update
sudo apt-get install build-essential cmake libglvnd-dev libjpeg-dev zlib1g-dev
```

For other Linux distributions, see the Habitat-Sim build guide for [0.3.1 (training)](https://github.com/facebookresearch/habitat-sim/blob/v0.3.1/BUILD_FROM_SOURCE.md) or [0.3.0 (evaluation)](https://github.com/facebookresearch/habitat-sim/blob/v0.3.0/BUILD_FROM_SOURCE.md).

## Training and data generation

DeepSpeed builds FusedAdam on first use. Install the **CUDA 12.1 Toolkit** and a compatible C++ compiler before training.

```bash
bash scripts/setup_train_env.sh
source .venv/navinone-train/bin/activate
```

The script checks out the pinned SenseNova-SI submodule and installs the pinned FlashAttention wheel. It builds Habitat-Sim to render trajectories and panoramas. If you already have the rendered inputs, pass `--skip-habitat` to `setup_train_env.sh`.

## Evaluation and serving

The server uses vLLM 0.23.0 and FlashInfer 0.6.12. It needs a CUDA 13-compatible driver and a C++ compiler to build GPU kernels on first launch.

```bash
bash scripts/setup_eval_env.sh
source .venv/navinone-eval/bin/activate
```

Closed-loop evaluation requires Habitat-Sim and the NVIDIA EGL runtime. Pass `--skip-habitat` to `setup_eval_env.sh` on machines that only serve the model.

**Server defaults**

- **Checkpoint** — `models/NavInOne-8B/`
- **Model name** — `navinone`
- **API endpoint** — `http://127.0.0.1:8000/v1`

vLLM downloads and caches the InternVL3-8B code on first use. For offline runs, populate the cache in advance. To reuse compiled kernels, run `bash scripts/run_eval.sh serve --reuse-compile-cache`.

The server listens on localhost. For remote evaluation, use a tunnel or set `--llm-url` to a reachable OpenAI-compatible `/v1` endpoint. If the endpoint requires authentication, set `NAVINONE_API_KEY` for that run. The evaluator uses `dummy` by default and ignores `OPENAI_API_KEY` for this endpoint.

## Troubleshooting

| Issue | What to check |
| --- | --- |
| Habitat-Sim build runs out of memory | Reduce parallel build jobs from 4 to 2 with `export NAVINONE_BUILD_JOBS=2`, then rerun setup. |
| Episodes load, but the simulator fails at reset | Check the HM3D scenes in `data/scenes/hm3d/val/` and their navigation meshes. On headless systems, verify that the NVIDIA EGL libraries match the loaded driver. |
| Evaluation exits with an incomplete result | Check `failed_episodes` (retries exhausted), `missing_episodes` (no result), and `metrics.aggregation_error` in `summary.json`. Any of these errors causes a nonzero exit. A completed episode where the agent misses a goal still counts as a valid result. |
| Evaluator cannot connect to the server | Check `--llm-url` after the model loads. For the default server, `curl -fsS http://127.0.0.1:8000/v1/models` should list `navinone`. |
| DeepSpeed fails to build FusedAdam | Verify that `nvcc` comes from CUDA 12.1 and that your C++ compiler supports this toolkit version. |
