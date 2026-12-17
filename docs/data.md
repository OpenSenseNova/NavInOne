# Data preparation

| Resource | Local directory | Used for |
| --- | --- | --- |
| NavInOne-Spatial | `data/navinone_spatial/` | Training and evaluation |
| HM3D v0.2 | `data/scenes/hm3d/` | Training and evaluation |
| MP3D | `data/scenes/mp3d/` | Training only |
| MultiON 2.0 | `data/multion/` | MultiON training and evaluation |

## NavInOne-Spatial

Download the task definitions and spatial annotations from [NavInOne-Spatial](https://huggingface.co/datasets/sensenova/NavInOne-Spatial) in either project environment.

```bash
hf download sensenova/NavInOne-Spatial --repo-type dataset --local-dir data/navinone_spatial
```

Check that `tasks/` and `region_topology/` sit directly under `data/navinone_spatial/`. If you already have the extracted bundle, link its root directory instead. In older bundles, rename `regions/` to `region_topology/` first.

```bash
mkdir -p data
ln -s /absolute/path/to/NavInOne-Spatial data/navinone_spatial
```

## Scenes and MultiON assets

[Request HM3D access](https://matterport.com/habitat-matterport-3d-research-dataset) and [generate an API token](https://my.matterport.com/settings/account/devtools) after approval. Enter the ID and secret when `download_data.sh` prompts you.

- **HM3D v0.2** — The script downloads the scene geometry, navigation meshes, semantic annotations, and scene configs.
- **MultiON 2.0** — It downloads both object sets and all four episode packages for the selected split.

**Training** — [Request MP3D access](https://niessner.github.io/Matterport/#download) and save the official downloader as `~/Downloads/download_mp.py`. Use Python 2.7 for the [Habitat archive](https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md#matterport3d-mp3d-dataset). If you already have the archive, put it under `outputs/mp3d/` and skip the Python 2.7 command.

```bash
source .venv/navinone-train/bin/activate
python2.7 ~/Downloads/download_mp.py --task habitat -o outputs/mp3d
bash scripts/download_data.sh train
```

The script extracts MP3D to `data/scenes/mp3d/` and downloads the HM3D and MultiON training splits. It also fetches HM3D validation scenes if the training manifest requires them. Training uses the 126 HM3D and 86 MP3D scenes listed in `tasks/train_scenes.json`.

**Evaluation** — Download the validation splits and check the episode definitions without starting the model server.

```bash
source .venv/navinone-eval/bin/activate
bash scripts/download_data.sh eval
bash scripts/run_eval.sh --check-data
```

Expect 114 LHPR-VLN episodes and 1,050 episodes for each of the four MultiON settings. This check reads the episode files without loading scene geometry or object meshes.

**LHPR-VLN-114 only** — Skip the MultiON downloads.

```bash
source .venv/navinone-eval/bin/activate
bash scripts/download_data.sh lhpr_vln_114
bash scripts/run_eval.sh lhpr_vln_114 --check-data
```

## Directory layout

```text
data/
├── navinone_spatial/
│   ├── region_topology/{hm3d,mp3d}/<scene>/
│   └── tasks/
│       ├── train_scenes.json
│       ├── train/{lhpr_vln_original,lhpr_vln_added,multion_original,multion_added}.json.gz
│       └── test/
│           ├── lhpr_vln_114.jsonl
│           └── multion/<setting>.json
├── scenes/
│   ├── hm3d/
│   │   ├── hm3d_annotated_basis.scene_dataset_config.json
│   │   └── {train,val}/<scene>/
│   └── mp3d/<scene>/
└── multion/
    ├── data/{3_ON_CYL,3_ON_REAL,5_ON_CYL,5_ON_REAL}/{train,val}/content/
    └── objects/{multion_cyl_objects,multion_real_objects}/
```

You can symlink existing datasets to the paths above. Generated files go under `outputs/`.

## Manual downloads

**HM3D** — From the [v0.2 downloads](https://github.com/matterport/habitat-matterport-3dresearch), extract `habitat`, `semantic-annots`, and `semantic-configs` into `data/scenes/hm3d/<split>/`. Use `train` for training and `val` for evaluation. Move `hm3d_annotated_basis.scene_dataset_config.json` up one level to `data/scenes/hm3d/`.

- **LHPR-VLN** uses the annotated HM3D scene configuration and semantic annotations. Its navigation meshes are in `data/navinone_spatial/region_topology/hm3d/`.
- **MultiON** uses each scene's `.basis.navmesh` file.

**MP3D (training only)** — Extract the Habitat ZIP so that each scene's `.glb`, `.navmesh`, and semantic files are in `data/scenes/mp3d/<scene>/`.

**[MultiON 2.0](https://github.com/3dlg-hcvc/mopa#downloading-data-and-checkpoints)** — Extract the [cylinders (CYL)](https://aspis.cmpt.sfu.ca/projects/multion-challenge/2022/challenge/dataset/multion_cyl_objects) and [natural objects (NAT)](https://aspis.cmpt.sfu.ca/projects/multion-challenge/2022/challenge/dataset/multion_real_objects) to `data/multion/objects/`. The archives use `REAL` for the paper's `NAT` settings.

| Setting | Package | Training episodes | Validation episodes |
| --- | --- | --- | --- |
| 3ON-CYL | `3_ON_CYL` | [train](https://aspis.cmpt.sfu.ca/projects/multion-challenge/2022/challenge/dataset/3_ON_CYL_train) | [val](https://aspis.cmpt.sfu.ca/projects/multion-challenge/2022/challenge/dataset/3_ON_CYL_val) |
| 3ON-NAT | `3_ON_REAL` | [train](https://aspis.cmpt.sfu.ca/projects/multion-challenge/2022/challenge/dataset/3_ON_REAL_train) | [val](https://aspis.cmpt.sfu.ca/projects/multion-challenge/2022/challenge/dataset/3_ON_REAL_val) |
| 5ON-CYL | `5_ON_CYL` | [train](https://aspis.cmpt.sfu.ca/projects/multion-challenge/2022/challenge/dataset/5_ON_CYL_train) | [val](https://aspis.cmpt.sfu.ca/projects/multion-challenge/2022/challenge/dataset/5_ON_CYL_val) |
| 5ON-NAT | `5_ON_REAL` | [train](https://aspis.cmpt.sfu.ca/projects/multion-challenge/2022/challenge/dataset/5_ON_REAL_train) | [val](https://aspis.cmpt.sfu.ca/projects/multion-challenge/2022/challenge/dataset/5_ON_REAL_val) |

Place episode files in `data/multion/data/<package>/<split>/content/`. Use `train` or `val` for `<split>`.

- **3ON-CYL validation** — Move `3_ON_CYL_val/val/` to `data/multion/data/3_ON_CYL/val/`.
- **5ON training** — Move `content/` from `5_ON_*_train/` into the corresponding package's `train/` directory.

## Training

NavInOne-Spatial includes original and additional tasks for both benchmarks. The file `tasks/train/multion_original.json.gz` adds instructions and subgoals to 5,020 original MultiON episodes.

**Optional** — Run `PYTHONPATH=src python -B -m navinone.prepare_tasks` to list the 502 required MultiON shards in `outputs/data/tasks/original/multion/shards.json`. Paths are relative to each package's `train/content/` directory.

```bash
source .venv/navinone-train/bin/activate
bash scripts/generate_train_trajectories.sh
bash scripts/prepare_train_data.sh
```

| Training data | Default path under `outputs/data/` |
| --- | --- |
| Trajectories and RGB frames | `generation/trajectories/{original,added}/{lhpr_vln,multion}/` |
| Scene panoramas | `generation/panoramas/{hm3d,mp3d}/` |
| QA examples | `qa/` |
| Same-region QA examples | `qa/panoramas/{lhpr_vln,multion}/` |
| Training manifest | `training-mix/data_mix.json` |

Each trajectory includes RGB frames and metadata. LHPR-VLN uses `task.json` and `spatial_memory.json`. MultiON uses `trajectory.json`.

The scripts generate question–answer (QA) examples from trajectories, panoramas, and region annotations. The five tasks cover action prediction, subgoal decomposition, semantic region identification, same-region judgment, and target visibility judgment.

For the additional LHPR-VLN trajectories, each QA type spans two numbered shards to preserve sampling order. Same-region examples come from panoramas and are stored separately.

The [sampling plan](../configs/train/sampling.json) sets repetition counts and additional samples per QA source. Each epoch contains about 13.03 million examples, split evenly between LHPR-VLN and MultiON.

For a custom mixture, run `bash scripts/run_train.sh --metadata <file>`. If you set `--output` in `prepare_train_data.sh`, the manifest is `<output>/training-mix/data_mix.json`.

## Evaluation

- **LHPR-VLN-114** — The bundle includes all 114 test episodes in `tasks/test/lhpr_vln_114.jsonl`.
- **MultiON 2.0** — Use the instructions in `tasks/test/multion/` with the original validation episodes and objects. The evaluator matches each instruction to an episode by `<scene-directory>__<episode_id>`.
