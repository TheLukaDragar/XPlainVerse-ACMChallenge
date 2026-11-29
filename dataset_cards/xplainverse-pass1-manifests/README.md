---
license: mit
task_categories:
- image-classification
tags:
- deepfake-detection
- xplainverse
- manifest
---

# XPlainVerse Pass-1 training manifests

Parquet row lists for reproducing **Pass-1 detector** training in
[TheLukaDragar/XPlainVerse-ACMChallenge](https://github.com/TheLukaDragar/XPlainVerse-ACMChallenge)
(CodaBench submission **801131**). These files list **paths and labels only** — not image bytes.

## Files

| Path in this repo | Rows | Used for |
|---|---:|---|
| `manifest_trainval_pooled.parquet` | 559,000 | XP train+val (minus 1k holdout) |
| `manifest_val_holdout.parquet` | 1,000 | Fusion weight / threshold selection |
| `manifest_val_holdout_tta.parquet` | 2,000 | Holdout TTA (`view`) |
| `manifest_test.parquet` | 200,000 | Test inference layout (unlabeled) |
| `manifest_test_tta.parquet` | 400,000 | Test TTA (`orig` + `flip`) |
| `external/manifest_all_v3.parquet` | 2,965,261 | SigLIP2+DINOv2 mix (OpenFake 0–23, …) |
| `external/manifest_all_v4.parquet` | 3,242,904 | v3 + NTIRE (DINOv3-MAC) |
| `external/manifest_all_v4_full.parquet` | 3,243,347 | v4 + holdout row |

Column reference and rebuild commands: GitHub README §3.

## Important: `image_path` values

Paths are **absolute paths from the Ljubljana training cluster** (e.g. `/primoz/...`).
Rewrite prefixes to match your layout, or rebuild manifests with the same builders
and `XPLAINVERSE_DATA_ROOT` / external roots from the GitHub repo.

## Download

```bash
pip install huggingface_hub
huggingface-cli download theluka2/xplainverse-pass1-manifests \
  --local-dir research/experiments/02_pass1_classifier/manifests \
  --repo-type dataset
```

## Rebuild instead of download

```bash
python3 research/experiments/02_pass1_classifier/build_manifest.py
python3 research/experiments/02_pass1_classifier/build_manifest_external.py --only all_v3
python3 research/experiments/02_pass1_classifier/build_manifest_external.py --only all_v4
python3 research/experiments/02_pass1_classifier/build_test_manifest.py
```

## Related

- Weights: [huggingface.co/theluka2](https://huggingface.co/theluka2)
- Paper: *Metric-Aligned GRPO for Explainable Deepfake Detection* (MRAC '26)