---
license: apache-2.0
library_name: pytorch
pipeline_tag: image-classification
tags:
  - xplainverse
  - deepfake-detection
  - siglip2
  - dinov2
datasets:
  - Abhijeet8901/XPlainVerse
  - ComplexDataLab/OpenFake
  - IntMeGroup/DFBench
  - saberzl/SID_Set
base_model:
  - google/siglip2-so400m-patch14-384
  - facebook/dinov2-large
---

# XPlainVerse Pass-1 — SigLIP2 + DINOv2 ensemble

Binary image classifier (`real` / `fake`) for the [ACM MM 2026 XPlainVerse](https://explainable-deepfake-detection.github.io/) challenge. One branch of the University of Ljubljana (FRI) two-tower detector.

At submission, logits are fused with [theluka2/xplainverse-pass1-dinov3-mac](https://huggingface.co/theluka2/xplainverse-pass1-dinov3-mac): **0.4 × ensemble + 0.6 × DINOv3**, decision threshold **0.360** (horizontal-flip TTA on test).

| | |
|---|---|
| **Output** | Scalar `p_fake` per image (TTA: mean of orig and flip) |
| **Backbones** | SigLIP2-SO400M + DINOv2-Large, both with LoRA |
| **Resolution** | 392 px |
| **Artifact** | `ckpt.pt` (~2 GB), includes `model_state_dict` and config |
| **Holdout macro-F1** | ~0.970 (1k stratified val rows, best epoch) |

Paper: MRAC '26, [10.1145/3840474.3840547](https://doi.org/10.1145/3840474.3840547). Code: [TheLukaDragar/XPlainVerse-ACMChallenge](https://github.com/TheLukaDragar/XPlainVerse-ACMChallenge).

## Architecture

Dual-stream ensemble (Bombek-style): SigLIP2 and DINOv2 encoders with LoRA (r=32, α=64), concatenated embeddings, linear head. Focal loss (γ=2, α=0.25), quality-agnostic augmentation.

## Training data

**Stage 1:** XPlainVerse train plus val (excluding 1k holdout), 559k images (`manifest_trainval_pooled.parquet`).

**Stage 2 (this checkpoint):** `manifest_all_v3.parquet` (2,965,261 images), warm-started from the stage-1 best checkpoint, 4 epochs, macro-F1 on holdout for model selection.

| Source | Images |
|---|---:|
| XPlainVerse (pooled train + val) | 559,000 |
| OpenFake (JPEG, groups 0–23) | 1,729,876 |
| DFBench (train split) | 436,385 |
| SID-Set (train + val) | 240,000 |

Manifests: [TheLukaDragar/XPlainVerse-ACMChallenge](https://github.com/TheLukaDragar/XPlainVerse-ACMChallenge) (`manifest_all_v3.parquet` in repo).

## Usage

```python
from huggingface_hub import hf_hub_download

ckpt = hf_hub_download("theluka2/xplainverse-pass1-siglip2-dinov2", "ckpt.pt")

# Requires project code:
from research.experiments.02_pass1_classifier.load_ensemble_ckpt import load_ensemble_checkpoint
model, cfg = load_ensemble_checkpoint(ckpt, device="cuda:0")
```

Test-time inference with TTA: `eval_ensemble_test.py` and `manifest_test_tta.parquet` in the GitHub repository. Supplementary files `run_args.json` and `metrics.json` document the training run.

## License

Apache-2.0 for this checkpoint. SigLIP2 and DINOv2 base weights follow their respective licenses.