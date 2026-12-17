# Model weights

| Resource | Local directory | Used for |
| --- | --- | --- |
| SenseNova-SI-1.4-InternVL3-8B | `models/SenseNova-SI-1.4-InternVL3-8B/` | Model initialization |
| NavInOne-8B | `models/NavInOne-8B/` | Closed-loop evaluation |

## Training

The training setup script checks out the SenseNova-SI code. Download the [SenseNova-SI-1.4-InternVL3-8B](https://huggingface.co/sensenova/SenseNova-SI-1.4-InternVL3-8B) weights at the revision used in the paper.

```bash
source .venv/navinone-train/bin/activate
hf download sensenova/SenseNova-SI-1.4-InternVL3-8B \
  --revision 60d0d3807f2335be57f87993bed797301361f64c \
  --local-dir models/SenseNova-SI-1.4-InternVL3-8B
```

## Evaluation

Download [NavInOne-8B](https://huggingface.co/sensenova/NavInOne-8B) for LHPR-VLN-114 and MultiON 2.0.

```bash
source .venv/navinone-eval/bin/activate
hf download sensenova/NavInOne-8B --local-dir models/NavInOne-8B
```

Check that `models/NavInOne-8B/` contains `model.safetensors.index.json` and every weight shard listed in the index.
