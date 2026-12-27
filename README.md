# NavInOne: Joint Capability Learning for Sequential Multi-Object Navigation

<p align="center">
  <a href="https://arxiv.org/abs/2612.37792"><img alt="arXiv:2612.37792" src="https://img.shields.io/badge/arXiv-2612.37792-b31b1b?style=flat-square&logo=arxiv&logoColor=white" height="20" /></a>
  <a href="https://opensensenova.github.io/NavInOne/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-176967?style=flat-square" height="20" /></a>
  <a href="https://huggingface.co/sensenova/NavInOne-8B"><img alt="Hugging Face model" src="https://img.shields.io/badge/Hugging_Face-Model-ffc107?style=flat-square&logo=huggingface&logoColor=black" height="20" /></a>
  <a href="https://modelscope.cn/models/SenseNova/NavInOne-8B"><img alt="ModelScope model" src="https://img.shields.io/badge/ModelScope-Model-476dff?style=flat-square&logo=modelscope&logoColor=white" height="20" /></a>
  <a href="https://huggingface.co/datasets/sensenova/NavInOne-Spatial"><img alt="Hugging Face dataset" src="https://img.shields.io/badge/Hugging_Face-Dataset-ffc107?style=flat-square&logo=huggingface&logoColor=black" height="20" /></a>
  <a href="https://modelscope.cn/datasets/SenseNova/NavInOne-Spatial"><img alt="ModelScope dataset" src="https://img.shields.io/badge/ModelScope-Dataset-476dff?style=flat-square&logo=modelscope&logoColor=white" height="20" /></a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="NavInOne combines navigation skills in one multimodal model and achieves 2.6 times the success rate of its modular variant on LHPR-VLN.">
</p>

We introduce NavInOne, which jointly learns navigation actions and their supporting judgments in a single multimodal model and uses spatial memory and visual stop verification to guide execution across successive goals. During navigation, a runtime harness records the model's spatial judgments in a persistent topology, making prior experience available to action prediction even as goals change.

## Environment Setup

Training and evaluation use separate Python environments. Both require Linux x86-64, an NVIDIA GPU, Git, and `uv`.

```bash
# Training
bash scripts/setup_train_env.sh

# Evaluation
bash scripts/setup_eval_env.sh
```

[Environment setup and troubleshooting →](docs/environment.md)

## Data Preparation

**1. Request access to the scenes**

- **Training and evaluation** — [Request HM3D access](https://matterport.com/habitat-matterport-3d-research-dataset), then [create a Matterport API token](https://my.matterport.com/settings/account/devtools). Enter the token ID and secret when prompted.
- **Training only** — [Request MP3D access](https://niessner.github.io/Matterport/#download) and save the official `download_mp.py` in `~/Downloads/`. This downloader requires Python 2.7.

**2. Download the data**

[NavInOne-Spatial](https://huggingface.co/datasets/sensenova/NavInOne-Spatial) provides task definitions and spatial annotations. `download_data.sh` downloads HM3D scenes and MultiON 2.0 assets and unpacks them under `data/`.

**Training**

```bash
source .venv/navinone-train/bin/activate
hf download sensenova/NavInOne-Spatial --repo-type dataset --local-dir data/navinone_spatial
python2.7 ~/Downloads/download_mp.py --task habitat -o outputs/mp3d
bash scripts/download_data.sh train
```

**Evaluation** — The final command checks for 114 LHPR-VLN episodes and 1,050 episodes per MultiON setting.

```bash
source .venv/navinone-eval/bin/activate
hf download sensenova/NavInOne-Spatial --repo-type dataset --local-dir data/navinone_spatial
bash scripts/download_data.sh eval
bash scripts/run_eval.sh --check-data
```

[Manual downloads, directory layout, and data checks →](docs/data.md)

## Model Checkpoints

**Training** — Initialize NavInOne from [SenseNova-SI-1.4-InternVL3-8B](https://huggingface.co/sensenova/SenseNova-SI-1.4-InternVL3-8B).

```bash
source .venv/navinone-train/bin/activate
hf download sensenova/SenseNova-SI-1.4-InternVL3-8B \
  --revision 60d0d3807f2335be57f87993bed797301361f64c \
  --local-dir models/SenseNova-SI-1.4-InternVL3-8B
```

**Evaluation** — Use [NavInOne-8B](https://huggingface.co/sensenova/NavInOne-8B) for both benchmarks.

```bash
source .venv/navinone-eval/bin/activate
hf download sensenova/NavInOne-8B --local-dir models/NavInOne-8B
```

[Checkpoint versions and required files →](docs/weights.md)

## Training

```bash
source .venv/navinone-train/bin/activate
bash scripts/generate_train_trajectories.sh
bash scripts/prepare_train_data.sh
```

**Training settings from the paper**

- **GPUs** — 64 (8 nodes × 8 GPUs)
- **Batch size per GPU** — 4 examples
- **Gradient accumulation** — 8 steps
- **Global batch size** — 2,048 examples
- **Training duration** — 1 epoch (6,361 optimizer updates)

Set `MASTER_ADDR` to the address of node 0. Use the same `MASTER_PORT` on all nodes and a unique `NODE_RANK` (0–7) per node.

On each node, activate the training environment and start the run.

```bash
bash scripts/run_train.sh
```

To resume, add `--resume-from-checkpoint <checkpoint-dir>` on each node and keep the original inputs and settings. The checkpoint must be under `outputs/` and include optimizer and scheduler states.

## Evaluation

**Terminal 1 — Start the model server**

```bash
source .venv/navinone-eval/bin/activate
bash scripts/run_eval.sh serve
```

**Terminal 2 — Run evaluation once the server is ready**

```bash
source .venv/navinone-eval/bin/activate
bash scripts/run_eval.sh
```

The default run covers LHPR-VLN-114 and all four MultiON 2.0 settings. Results are saved to `outputs/eval/`.

| Subset | Command |
| --- | --- |
| LHPR-VLN-114 | `bash scripts/run_eval.sh lhpr_vln_114` |
| MultiON 2.0 | `bash scripts/run_eval.sh multion_2_0` |
| MultiON 2.0 (3ON-CYL) | `bash scripts/run_eval.sh multion_2_0 --setting 3ON_CYL` |

## Benchmark Results

Both benchmarks use the same NavInOne-8B checkpoint. All scores are percentages (higher is better). **SR** and **Success** measure how often the agent reaches every goal in order.

**LHPR-VLN-114** · 114 test episodes

| Method | SR | ISR | CSR | CGT |
| :--- | ---: | ---: | ---: | ---: |
| NavInOne | **11.40** | 31.63 | 25.77 | 27.20 |

**MultiON 2.0** · 1,050 validation episodes per setting

| Setting | Success | Progress | SPL | PPL |
| :--- | ---: | ---: | ---: | ---: |
| 3ON-CYL | **41.33** | 54.03 | 12.00 | 17.39 |
| 3ON-NAT | **39.24** | 53.68 | 11.54 | 17.49 |
| 5ON-CYL | **25.90** | 44.32 | 6.91 | 12.46 |
| 5ON-NAT | **22.76** | 42.76 | 6.09 | 12.08 |

*3ON and 5ON refer to sequences of 3 and 5 goals. Targets are cylinders (CYL) or natural objects (NAT).*

## Acknowledgments

- [LHPR-VLN](https://hcplab-sysu.github.io/LH-VLN/) · [Code and data](https://github.com/HCPLab-SYSU/LH-VLN#lhpr-vln-dataset)
- [Habitat-Matterport 3D (HM3D)](https://aihabitat.org/datasets/hm3d/)
- [Matterport3D (MP3D)](https://niessner.github.io/Matterport/)
- [MultiON 2.0](https://3dlg-hcvc.github.io/mopa/) · [Dataset downloads](https://github.com/3dlg-hcvc/mopa#downloading-data-and-checkpoints)

## Citation

```bibtex
@article{zuo2026navinone,
  title   = {{NavInOne}: Joint Capability Learning for Sequential Multi-Object Navigation},
  author  = {Zuo, Jing and Xiao, Hongcan and Yin, Wanqi and
             Wen, Beichen and Qian, Oscar and Pan, Liang and
             Yang, Lei and Cai, Zhongang and Qi, Yonggang},
  journal = {arXiv preprint arXiv:2612.37792},
  year    = {2026}
}
```
