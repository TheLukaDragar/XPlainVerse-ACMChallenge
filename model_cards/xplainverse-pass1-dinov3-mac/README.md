---
license: apache-2.0
library_name: pytorch
pipeline_tag: image-classification
tags:
  - xplainverse
  - deepfake-detection
  - dinov3
  - mac
datasets:
  - Abhijeet8901/XPlainVerse
  - ComplexDataLab/OpenFake
  - IntMeGroup/DFBench
  - saberzl/SID_Set
  - deepfakesMSU/NTIRE-RobustAIGenDetection-train
base_model:
  - facebook/dinov3-vitl16-pretrain-lvd1689m
---

# XPlainVerse Pass-1 — DINOv3-MAC

Binary image classifier for XPlainVerse. DINOv3-Large backbone with a MAC classification head (DINO-MAC recipe), trained as a decorrelated second tower for logit fusion with [theluka2/xplainverse-pass1-siglip2-dinov2](https://huggingface.co/theluka2/xplainverse-pass1-siglip2-dinov2).

| | |
|---|---|
| **Output** | `p_fake` (512 px input; TTA supported) |
| **Backbone** | `vit_large_patch16_dinov3.lvd1689m` (gated on Hugging Face) |
| **Head** | MAC over last 4 layers; LoRA on attention qkv (r=32, α=64) |
| **Artifact** | `ckpt.pt` (~1.3 GB) |
| **Holdout macro-F1** | ~0.974 this run; ~0.979 with TTA (1k val holdout) |

Fusion weight at submission: **0.6** DINOv3 + **0.4** ensemble, threshold **0.360**.

Paper: MRAC '26, [10.1145/3840474.3840547](https://doi.org/10.1145/3840474.3840547). Code: [TheLukaDragar/XPlainVerse-ACMChallenge](https://github.com/TheLukaDragar/XPlainVerse-ACMChallenge).

## Training data

`manifest_all_v4.parquet` (3,242,904 images): all_v3 plus NTIRE 2026 AIGen Detection train (277,643).

| Source | Images |
|---|---:|
| XPlainVerse (pooled) | 559,000 |
| OpenFake (JPEG 0–23) | 1,729,876 |
| DFBench train | 436,385 |
| SID-Set train + val | 240,000 |
| NTIRE AIGen train | 277,643 |

2 epochs, focal loss, deep supervision, macro-F1 on the same 1k XPlainVerse holdout as the ensemble.

## Usage

Accept the [DINOv3 license](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) before downloading the backbone.

```python
from huggingface_hub import hf_hub_download
import torch
from research.experiments.02_pass1_classifier.dinov3_mac_model import create_dinov3_mac

path = hf_hub_download("theluka2/xplainverse-pass1-dinov3-mac", "ckpt.pt")
model = create_dinov3_mac(pretrained=False)
state = torch.load(path, map_location="cpu")
model.load_state_dict(state.get("model_state", state), strict=True)
model.eval()
```

Fused test labels: `scripts/build_fused_detection_submission.py` in the GitHub repo. `run_args.json` and `metrics.json` record training hyperparameters and validation curves.

## License

Apache-2.0 for this checkpoint. DINOv3 weights require the Facebook Research license.