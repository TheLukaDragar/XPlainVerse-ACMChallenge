# Metric-Aligned Group Relative Policy Optimization for Explainable Deepfake Detection

Official code and checkpoints for the University of Ljubljana (FRI) entry in the
[ACM Multimedia 2026 XPlainVerse challenge](https://explainable-deepfake-detection.github.io/)
(CodaBench **theluka**, submission **801131**).

Luka Dragar, Peter Peer, Vitomir Štruc, Borut Batagelj — MRAC '26, ACM Multimedia Retrieval
([DOI 10.1145/3840474.3840547](https://doi.org/10.1145/3840474.3840547)).
Paper: `research/main_camera_ready.tex`.

| | |
|---|---|
| Challenge task | `label`, `complex_explanation`, `simple_explanation` per image |
| Result | 7th overall (0.791); **1st** complex BERTScore-F1 (0.712) |
| Weights | [huggingface.co/theluka2](https://huggingface.co/theluka2) |

---

## Architecture

Predict-then-explain: a vision detector fixes **real/fake**, then GRPO-trained Qwen3-VL models
produce the complex and (for fakes) simple explanations.

![System architecture — detector, complex VLM, simple compressor](docs/teaser_system_architecture.png)

| Stage | Model | Output |
|---|---|---|
| Pass 1 — detection | SigLIP2+DINOv2 MLP + DINOv3-MAC ensemble | `label` |
| Pass 2 — complex | Qwen3-VL-8B (SFT + metric-aligned GRPO), verdict-conditioned prompts | `complex_explanation` |
| Pass 3 — simple | Qwen3-VL-8B text-only compressor (SFT + GRPO); real → copy complex | `simple_explanation` |

Vector source: [`docs/teaser_system_architecture.pdf`](docs/teaser_system_architecture.pdf) (paper figure).

Below: repo layout, Docker/Apptainer, dataset prep, training scripts, evaluation.

---

## 1. Repository structure

```
XPlainVerse-ACMChallenge/
├── evaluation/                 Official val scorer (BERT, SLE, Qwen entity/facts)
│   ├── evaluate_val.py
│   ├── data/val_ground_truth.jsonl
│   ├── env/                    conda/pip pins for the scorer
│   └── README.md               How to run the scorer
├── evaluator_codabench/        Vendored CodaBench test scorer (detection+BERT+SLE)
├── dataset/                    Prompt files + JSONL builders for ms-swift
│   ├── prompt.txt / prompt_v2.txt
│   ├── build_swift_jsonl.py    v1 JSONL
│   └── build_swift_jsonl_v2.py v2 JSONL (what we trained)
├── research/experiments/
│   ├── 01_gold_verdict/        Label-conditioning ablation
│   ├── 02_pass1_classifier/    Detector train/eval + external manifests
│   └── 03_grpo/                GRPO reward plugins
├── scripts/                    Slurm / Apptainer launchers
├── docker/
│   ├── Dockerfile              Eval / vLLM image
│   └── Dockerfile.lj           Lj training image (flash_attn, timm, GRPO)
├── docs/                       Paper figures (`teaser_system_architecture.*`)
├── model_cards/                HF model card sources (theluka2/*)
├── dataset_cards/              HF dataset card sources (Pass-1 manifests)
├── baselines/                  Organizer-style Qwen3-VL / InternVL SFT notes
├── notes/ARCHIVE.md            Disk paths, CodaBench IDs, backup list
└── notes/submissions.md        Submission log
```

Generated artifacts (gitignored): `dataset/*.jsonl`, Pass-1 manifests
(**[HF dataset](https://huggingface.co/datasets/theluka2/xplainverse-pass1-manifests)**),
`baseline_models/`, `runs/`, `wandb/`.

---

## 2. Setup

Training and scoring need a pinned **Python + CUDA + PyTorch + vLLM** stack.
That stack is defined as Docker images in this repo. Install Docker (or
Apptainer on HPC) and run inside an image instead of mixing packages into
the host Python.

### 2.1 Docker vs Apptainer

**Docker** builds and runs the image on a normal workstation:

```bash
docker build -f docker/Dockerfile -t xplainverse:dev .
docker run --gpus all -v "$PWD":/work -w /work xplainverse:dev python3 -c 'import torch; print(torch.__version__)'
```

**Apptainer** (formerly Singularity) is the usual runtime on shared GPU
clusters, which often do not allow Docker. It can pull the same image from
a registry (`docker://ghcr.io/...`) and run it with GPU access (`--nv`). You
can also convert it to a single `.sif` file:

```bash
apptainer pull xplainverse.sif docker://ghcr.io/thelukadragar/xplainverse-acmchallenge:latest
apptainer exec --nv xplainverse.sif python3 -c 'import torch; print(torch.__version__)'
```

Recipes live in git. Built images live on **GitHub Container Registry (GHCR)**.
GitHub Actions publishes them:

| Recipe | Workflow | Image |
|---|---|---|
| `docker/Dockerfile` | `.github/workflows/container.yml` | `ghcr.io/thelukadragar/xplainverse-acmchallenge` |
| `docker/Dockerfile.lj` | `.github/workflows/container-lj.yml` | `ghcr.io/thelukadragar/xplainverse-acmchallenge-lj` |

Tags: `latest` and `sha-<7hex>`. Both images start from
`nvidia/cuda:13.0.0-devel-ubuntu22.04` (CUDA 13, Python 3.10).

If the GHCR packages are private, authenticate before pull:

```bash
# Docker
echo "$GHCR_TOKEN" | docker login ghcr.io -u USERNAME --password-stdin

# Apptainer
export APPTAINER_DOCKER_USERNAME=USERNAME
export APPTAINER_DOCKER_PASSWORD=<GitHub PAT with read:packages>
```

### 2.2 What each image is for

| | Eval / inference | Training (`-lj`) |
|---|---|---|
| File | `docker/Dockerfile` | `docker/Dockerfile.lj` |
| Contains | torch 2.11+cu130, vLLM, evaluator pins, ms-swift | same, plus `flash_attn`, `timm`, DeepSpeed |
| Use | scoring, vLLM generation, Qwen judge | detector training, VLM SFT, GRPO |

Build locally (only needed if you change dependencies):

```bash
docker build -f docker/Dockerfile -t xplainverse:dev .
docker build -f docker/Dockerfile.lj -t xplainverse-lj-train:latest .
```

See `docker/README.md`.

### 2.3 Scoring without a GPU container

For BERT / SLE / Qwen scoring of a submission JSONL, a conda env is enough:

```bash
cd evaluation
conda env create -f env/xplainverse_eval_env.yml
conda activate xplainverse_eval_full
python evaluate_val.py --help
```

- `evaluation/env/xplainverse_eval_env.yml` -- Python 3.10
- `evaluation/env/xplainverse_eval_env.txt` -- pip pins (`transformers` git SHA, BERTScore, SLE)

Keep this env separate from vLLM/training.

### 2.4 Runtime variables (vLLM)

```bash
export PYTHONNOUSERSITE=1
export TORCH_COMPILE_DISABLE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export LD_LIBRARY_PATH="/usr/local/lib/python3.10/dist-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
```

### 2.5 Data and output paths

Point the code at your disks with environment variables. Bind-mount those
directories into Docker or Apptainer (`-v` / `-B`).

| Role | Variable | Typical layout |
|---|---|---|
| Official XPlainVerse | `XPLAINVERSE_DATA_ROOT` | `$XPLAINVERSE_DATA_ROOT/{train,val,test}/` plus `manifest.jsonl` per split |
| External detector data | `XPLAINVERSE_EXTERNAL_ROOT` | extracted JPEGs / unzipped HF dumps |
| Checkpoints and logs | `OUTPUT_DIR` or `LJ_RUNS_ROOT` | one directory per run |
| This repo | cwd | clone of this git repository |

JSONL builders and training scripts read `XPLAINVERSE_DATA_ROOT`. Detector
manifests store absolute `image_path` values, so rebuild them if you move data.

HPC launch helpers (Slurm + Apptainer) are in `scripts/`
(`lj_ghcr_image_exec.sh`, `lj_gpu_exec.sh`). Details: `scripts/LJ_TRAINING.md`.

---

## 3. Datasets and how to prepare them

Two different data products:

1. **Images** on disk (official XPlainVerse + optional external sets).
2. **Lists of those images** — parquet manifests for the detector, JSONL for the
   VLMs. Submitted Pass-1 lists live on Hugging Face
   [`theluka2/xplainverse-pass1-manifests`](https://huggingface.co/datasets/theluka2/xplainverse-pass1-manifests)
   (not in git). They store **absolute** `image_path`s from the machine that
   built them — rewrite prefixes or rebuild if your data lives elsewhere.

   ```bash
   pip install huggingface_hub
   huggingface-cli download theluka2/xplainverse-pass1-manifests \
     --local-dir research/experiments/02_pass1_classifier/manifests \
     --repo-type dataset
   ```

   Card source: `dataset_cards/xplainverse-pass1-manifests/README.md`.

Trainers only need `image_path` and `label_int`. Extra columns identify the mix.

| Column | Type | Meaning |
|---|---|---|
| `sample_id` | str | Image id (XPlainVerse hash, or a prefixed external id). |
| `image_path` | str | Absolute path to the JPEG/WebP/PNG. |
| `label` | str | `real` or `fake`. Missing on unlabeled test. |
| `label_int` | int | `0` real, `1` fake, `-1` unlabeled (test). |
| `view` | str | Test/holdout TTA only: `orig` or `flip` (same file; flip is applied at load). |
| `source` | str | Combined mixes: `xplainverse`, `openfake`, `dfbench`, `sid_set`, `ntire`, `holdout`. |
| `generator` | str | Optional generator/model tag from the source dataset. |
| `split` | str | SID-Set `train`/`val`; unused on other sources. |
| `sid_label` | str | SID-Set fine label (`real` / `full_synthetic` / `tampered`); null elsewhere. |
| `file_exists` | bool | Present on some mix rows; builders drop missing files with `--require-exists`. |

Files on HF (same layout under `manifests/` after download):

| File | Rows | Columns |
|---|---:|---|
| `manifest_trainval_pooled.parquet` | 559,000 | `sample_id`, `image_path`, `label`, `label_int` |
| `manifest_val_holdout.parquet` | 1,000 | same |
| `manifest_val_holdout_tta.parquet` | 2,000 | + `view` |
| `manifest_test.parquet` | 200,000 | `sample_id`, `image_path`, `view`, `label_int` |
| `manifest_test_tta.parquet` | 400,000 | same |
| `external/manifest_all_v3.parquet` | 2,965,261 | + `source`, `generator`, `file_exists`, `split`, `sid_label` |
| `external/manifest_all_v4.parquet` | 3,242,904 | same |
| `external/manifest_all_v4_full.parquet` | 3,243,347 | same (`source=holdout` for the extra 1k) |

Set the roots first:

```bash
export XPLAINVERSE_DATA_ROOT=/path/to/XPlainVerse          # train/ val/ test/
export OPENFAKE_ROOT=.../OpenFake                          # HF parquet dump
export OPENFAKE_JPEG_ROOT=.../OpenFake_jpeg                # extracted JPEGs
export DFBENCH_ROOT=.../DFBench
export SID_SET_ROOT=.../SID_Set
export SID_SET_JPEG_ROOT=.../SID_Set_jpeg
export NTIRE_AIGEN_ROOT=.../NTIRE_AIGen
```

Column layouts: `research/experiments/02_pass1_classifier/external_datasets_FORMAT.md`.

### 3.1 XPlainVerse (required)

HuggingFace: [`Abhijeet8901/XPlainVerse`](https://huggingface.co/datasets/Abhijeet8901/XPlainVerse).
Val labels in-repo: `evaluation/data/val_ground_truth.jsonl`.

| Split | Real | Fake | Total | Layout |
|---|---:|---:|---:|---|
| Train | 130,000 | 320,000 | 450,000 | `$XPLAINVERSE_DATA_ROOT/train/` + `manifest.jsonl` |
| Val | 50,000 | 60,000 | 110,000 | `val/` |
| Test | 90,000 | 110,000 | 200,000 | `test/` (multipart tar on HF) |

Unpack test images:

```bash
XPLAINVERSE_DATA_ROOT=/path/to/XPlainVerse \
  ./scripts/download_extract_xplainverse_test.sh
```

That concatenates `test/test_images.tar.part-*` and extracts into `test/`.

Detector lists read the official split manifests (no JSONL required):

```bash
python3 dataset/sanity.py   # every path in train/val manifests exists

XPLAINVERSE_DATA_ROOT=/path/to/XPlainVerse \
  python3 research/experiments/02_pass1_classifier/build_manifest.py

XPLAINVERSE_DATA_ROOT=/path/to/XPlainVerse \
  python3 research/experiments/02_pass1_classifier/build_test_manifest.py
```

`build_manifest.py` writes train / val / 1k holdout / train+val pool.
`build_test_manifest.py` writes `manifest_test.parquet` and `manifest_test_tta.parquet`.

v2 JSONL is only for explainer SFT/GRPO (gitignored). Do not mix with v1.

```bash
python3 dataset/build_swift_jsonl_v2.py --data-root "$XPLAINVERSE_DATA_ROOT"
# or: bash scripts/build_train_v2_lj.sh
```

| v2 file | Role |
|---|---|
| `dataset/train_vlm_v2.jsonl` | Complex SFT. Fake refs kept if >=3 sentences and >=80 words. |
| `dataset/val_vlm_v2.jsonl` | Val with targets (SFT eval slice). Primary prompts only. |
| `dataset/val_vlm_infer_v2.jsonl` | All 110k val, user-only. |
| compressor JSONL | Fake-only complex -> simple. Reals excluded (GT simple == complex). |

The 1k holdout is for fusion weights and the 0.360 threshold. Explainers train
on official **train** only. The detector uses train + the rest of val +
external mixes.

### 3.2 External datasets for Pass-1 detector training

These are extra labeled images for the **Pass-1 detector only** (SigLIP2-DINOv2
and DINOv3-MAC). They are not used by the VLM explainers. The submitted
detector was trained on OpenFake + DFBench + SID-Set (`all_v3`); DINOv3-MAC
also used NTIRE (`all_v4`).

Download each HuggingFace dump, extract images, then `--only` that source.
`--require-exists` drops rows whose JPEG is missing (row counts will not match
ours unless the same files are present).

| Dataset | HF | Size | Pass-1 mix |
|---|---|---|---|
| OpenFake | `ComplexDataLab/OpenFake` | ~2.5-3.4 TB parquet | v3 and v4 |
| DFBench | `IntMeGroup/DFBench` | ~133 GB | v3 and v4, **train** only (436,506) |
| SID-Set | `saberzl/SID_Set` | ~131 GB | v3 and v4, train+val 240k (no HF test) |
| NTIRE 2026 AIGen | `deepfakesMSU/NTIRE-RobustAIGenDetection-train` | ~114 GB | v4 only (277,643) |
| GenImage | `ENSTA-U2IS/GenImage` | ~635 GB zips | not used |
| DRCT-2M | -- | -- | not used |

**OpenFake.** Images are bytes inside `core/train-*-of-*.parquet`. Extract, then
list:

```bash
python3 scripts/extract_openfake_jpeg_primoz.py --max-group 23
OPENFAKE_MAX_GROUP=23 python3 \
  research/experiments/02_pass1_classifier/build_manifest_external.py \
  --only openfake_jpeg --require-exists
```

**DFBench.** JSONL + 21 zips. Label A = real, B = generated. Do not use test.

```bash
./scripts/setup_dfbench_lj.sh
```

**SID-Set.** Labels `0` real, `1` full synthetic, `2` tampered; we map 1 and 2
to fake.

```bash
./scripts/setup_sid_set_lj.sh
```

**NTIRE train.** Six zips, `labels.csv` per shard (`0` real / `1` generated).

```bash
python3 research/experiments/02_pass1_classifier/build_manifest_external.py \
  --only ntire --require-exists
```

**GenImage** is unzip-then-walk (`train/ai` = fake, `train/nature` = real). Not
in v3/v4.

### 3.3 Combined detector manifests

| File | What it is | How to build |
|---|---|---|
| `manifest_all_v1.parquet` | XP pooled + OpenFake groups 0-14 + DFBench train | `--only all_v1` |
| `manifest_all_v2.parquet` | v1 + SID-Set | `--only all_v2` |
| `manifest_all_v3.parquet` | v2 with OpenFake groups **0-23** (~2.97M). SigLIP2-DINOv2. | `--only all_v3` |
| `manifest_all_v4.parquet` | v3 + NTIRE (~3.24M). DINOv3-MAC. | `--only all_v4` (builds v3 if missing) |

Combined builders need `manifest_trainval_pooled.parquet` from step 3.1.

```bash
EXT=research/experiments/02_pass1_classifier/build_manifest_external.py

python3 "$EXT" --only all_v1 --require-exists
python3 "$EXT" --only all_v2 --require-exists
python3 "$EXT" --only all_v3 --require-exists          # OpenFake 0-23
python3 "$EXT" --only all_v4 --require-exists          # + NTIRE
```

`--only all_v3` defaults `--openfake-max-group` to 23. Mix advice:
`research/experiments/02_pass1_classifier/DATA_MIX.md`.

### 3.4 Backbone weights (Pass-1)

DINOv3 is gated. Accept the license on HuggingFace, then:

```bash
huggingface-cli login
HF_TOKEN=hf_... ./scripts/download_pass1_models.sh    # DINOv3-L + SigLIP2-SO400M
```

Writes `baseline_models/pass1/` (gitignored).

---

## 4. What we train (after data is ready)

Four models. Two of them only look at the image and output **fake vs real**.
The other two write text. At test time they run in that order: detect, then
explain, then shorten the explanation.

```
image
  --> Pass-1 detectors (image in, p_fake out)
        SigLIP2-DINOv2 ensemble  on all_v3
        DINOv3-MAC               on all_v4
        fuse logits 0.6 DINOv3 + 0.4 ensemble, threshold 0.360
  --> Pass-2 Qwen3-VL-8B         image + predicted label --> complex_explanation
  --> compressor Qwen3-VL-8B     complex text only      --> simple_explanation
                                 (fakes only; reals copy the complex text)
```

Pass-1 does not need the VLM JSONL. Pass-2 and the compressor do not need the
external detector mixes. Train them on whatever GPUs you have; they only meet
at inference.

Use the **training** image from §2 (`docker/Dockerfile.lj`).

### 4.1 Pass-1 — SigLIP2 + DINOv2 ensemble

Two frozen vision backbones, a small LoRA on each, and a linear head. Input is
one image. Output is `p_fake`. Trained with focal loss. Validation is the 1k
holdout parquet from §3.

**Data:** `manifests/external/manifest_all_v3.parquet` (XPlainVerse pool +
OpenFake 0–23 + DFBench train + SID-Set). Monitor on
`manifests/manifest_val_holdout.parquet`.

The paper checkpoint was a **warm-start**: first train on XPlainVerse
`manifest_trainval_pooled.parquet`, then continue on the v3 mix. Launcher
defaults still point at `all_v1`; set `TRAIN_MANIFEST` to the v3 file.

```bash
# 1) XPlainVerse only (pooled train+val minus holdout)
bash scripts/run_pass1_ensemble_trainval_scratch_lj.sh

# 2) continue on the submitted mix
TRAIN_MANIFEST=research/experiments/02_pass1_classifier/manifests/external/manifest_all_v3.parquet \
INIT_BOMBEK=/path/to/step1/best_ckpt/ckpt.pt \
  bash scripts/run_pass1_ensemble_external_all_warmstart_lj.sh
```

Code: `research/experiments/02_pass1_classifier/train_ensemble.py`.

### 4.2 Pass-1 — DINOv3-MAC

A second detector on a different backbone (DINOv3-Large + MAC head) so fusion
has something to disagree with. Same holdout for model selection.

**Data:** `manifests/external/manifest_all_v4.parquet` (v3 + NTIRE). The
launcher defaults to `all_v3`; override it.

```bash
TRAIN_MANIFEST=research/experiments/02_pass1_classifier/manifests/external/manifest_all_v4.parquet \
  bash scripts/run_pass1_dinov3_mac_lj.sh
```

Code: `research/experiments/02_pass1_classifier/train_dinov3_mac.py`.
DINOv3 weights: §3.4.

At test time, run TTA (`orig` + horizontal `flip` rows in
`manifest_test_tta.parquet`), then:

```bash
python3 scripts/build_fused_detection_submission.py
```

That script is inference, not training. It writes the fused `label` used by
Pass-2.

### 4.3 Pass-2 — complex explanations (Qwen3-VL-8B)

One LoRA on Qwen3-VL-8B-Instruct. The model sees the **image** and a prompt
that already contains the Pass-1 label (`prompt_v2.txt`: hypothetical-real /
hypothetical-fake). It must write a technical paragraph in the organizer
style.

**Data:** `dataset/train_vlm_v2.jsonl` from §3.1 (official XPlainVerse **train**
only, not the external mixes). Two stages:

1. **SFT** — imitate the ground-truth complex text (1 epoch, LoRA rank 16,
   vision tower frozen).
2. **GRPO** — start from that SFT adapter. Reward is BERTScore-F1 against the
   GT complex text, plus a light verdict/format term
   (`research/experiments/03_grpo/grpo_reward.py`).

```bash
# SFT
bash scripts/train_vlm_v2_lj.sh

# GRPO jsonl (prompt-only rows + reward columns)
python3 research/experiments/03_grpo/build_grpo_jsonl.py \
  --in dataset/train_vlm_v2.jsonl --out dataset/train_grpo.jsonl

# GRPO (set ADAPTERS to the SFT checkpoint)
ADAPTERS=/path/to/vlm_v2/checkpoint-1655 \
  bash scripts/train_vlm_v2_grpo_lj.sh
```

### 4.4 Compressor — simple explanations

Same Qwen3-VL-8B, **text only** (no image). Input is a complex explanation;
output is a short plain-language sentence. Only **fake** rows: for reals the
organizer simple text is a copy of complex, so we do not train a compressor
there.

**Data:** compressor JSONL from `build_swift_jsonl_v2.py`. Again SFT then GRPO.
GRPO reward is the official simple metric: `0.7·BERT + 0.3·SLE`
(`research/experiments/03_grpo/compressor_reward.py`).

```bash
bash scripts/train_compressor_frida.sh          # SFT
bash scripts/train_compressor_grpo_lj.sh        # GRPO from that SFT adapter
```

### 4.5 Order

| Order | Train | Needs |
|---|---|---|
| 1 | Ensemble on XP pooled, then on `all_v3` | Pass-1 manifests, SigLIP2 + DINOv2 |
| 1 (parallel) | DINOv3-MAC on `all_v4` | Pass-1 manifests, gated DINOv3 |
| 2 | Complex SFT → GRPO | `train_vlm_v2.jsonl` |
| 2 (parallel) | Compressor SFT → GRPO | compressor JSONL |
| after | Fuse detectors, run Pass-2, compress fakes | the four checkpoints |

Checkpoints from these runs are listed in §6. Do not copy complex text into
the simple field.

---

## 5. Evaluate

Val scorer (this repo):

```bash
cd evaluation
python evaluate_val.py --submission /path/to/submission.jsonl --output-dir /path/to/results
python evaluate_val.py --submission ... --output-dir ... --skip-qwen   # BERT+SLE only
```

See `evaluation/README.md`. Pipeline on a val slice:
`scripts/eval_pipeline_v2_lj.sh`. Full 200k Qwen grounding:
`scripts/run_full_test_qwen_eval_lj.sh`. CodaBench-like:
`scripts/run_codabench_scorer_lj.sh`.

---

## 6. Checkpoints (Hugging Face)

Weights for the submitted pipeline live on
**[huggingface.co/theluka2](https://huggingface.co/theluka2)**. Each repo has a
model card (training data, fusion settings, copy-paste usage). Source copies:
`model_cards/` in this repository.

**Images for Pass-1** are not on HF (~3 TB across upstream datasets — §3.2).
Row lists are on
[`datasets/theluka2/xplainverse-pass1-manifests`](https://huggingface.co/datasets/theluka2/xplainverse-pass1-manifests);
use those with the official image downloads in §3.

### What to load for inference (CodaBench 801131)

| Step | Use this HF repo |
|---|---|
| Pass-1 ensemble | [`xplainverse-pass1-siglip2-dinov2`](https://huggingface.co/theluka2/xplainverse-pass1-siglip2-dinov2) |
| Pass-1 DINOv3-MAC | [`xplainverse-pass1-dinov3-mac`](https://huggingface.co/theluka2/xplainverse-pass1-dinov3-mac) |
| Fuse logits **0.6 DINOv3 + 0.4 ensemble**, thr **0.360**, test TTA | scripts in §4 |
| Complex explanation | [`xplainverse-qwen3vl-complex-grpo`](https://huggingface.co/theluka2/xplainverse-qwen3vl-complex-grpo) |
| Simple explanation (fakes) | [`xplainverse-qwen3vl-compressor-grpo`](https://huggingface.co/theluka2/xplainverse-qwen3vl-compressor-grpo) |

SFT adapters (`*-complex-sft`, `*-compressor-sft`) are training checkpoints only;
**GRPO** adapters match the public submission.

### All models

| Role | Hugging Face | ~Size | In submission? |
|---|---|---:|:---:|
| SigLIP2-DINOv2 on `all_v3` | [`xplainverse-pass1-siglip2-dinov2`](https://huggingface.co/theluka2/xplainverse-pass1-siglip2-dinov2) | 2 GB | yes |
| DINOv3-MAC on `all_v4` | [`xplainverse-pass1-dinov3-mac`](https://huggingface.co/theluka2/xplainverse-pass1-dinov3-mac) | 1.3 GB | yes |
| Complex SFT (init for GRPO) | [`xplainverse-qwen3vl-complex-sft`](https://huggingface.co/theluka2/xplainverse-qwen3vl-complex-sft) | 84 MB | no |
| Complex GRPO | [`xplainverse-qwen3vl-complex-grpo`](https://huggingface.co/theluka2/xplainverse-qwen3vl-complex-grpo) | 84 MB | yes |
| Compressor SFT | [`xplainverse-qwen3vl-compressor-sft`](https://huggingface.co/theluka2/xplainverse-qwen3vl-compressor-sft) | 167 MB | no |
| Compressor GRPO | [`xplainverse-qwen3vl-compressor-grpo`](https://huggingface.co/theluka2/xplainverse-qwen3vl-compressor-grpo) | 167 MB | yes |

### Download

```bash
pip install huggingface_hub

# Pass-1
huggingface-cli download theluka2/xplainverse-pass1-siglip2-dinov2 ckpt.pt --local-dir ./ckpts/ensemble
huggingface-cli download theluka2/xplainverse-pass1-dinov3-mac ckpt.pt --local-dir ./ckpts/dinov3

# Pass-2 + compressor (LoRA adapters)
huggingface-cli download theluka2/xplainverse-qwen3vl-complex-grpo --local-dir ./ckpts/complex_grpo
huggingface-cli download theluka2/xplainverse-qwen3vl-compressor-grpo --local-dir ./ckpts/compressor_grpo
```

Point training scripts at the local dirs, or pass the repo id to `PeftModel.from_pretrained`
/ `hf_hub_download` as in each model card.

### Local backup paths

If you trained on the Lj cluster, the same files may still exist under
`$LJ_RUNS_ROOT` (default `~/luka/runs`):

| Role | Path under `~/luka/runs/` |
|---|---|
| Ensemble v3 | `pass1_ensemble/external_all_v3_warmstart_20260615-105316/best_ckpt/ckpt.pt` |
| DINOv3-MAC | `pass1_dinov3_mac/dinov3_mac_20260616-205827/best_ckpt/ckpt.pt` |
| Complex SFT | `vlm_v2/run-20260529-104845/checkpoint-1655` |
| Complex GRPO | `vlm_v2_grpo/job_48855/checkpoint-26400` |
| Compressor SFT | `compressor_vl/checkpoint-10000` |
| Compressor GRPO | `compressor_grpo/20260613-201713/checkpoint-4800` |
| CodaBench zip | `submission_dinov3fused_036_flippatch/` (801131) |

Further detail: `notes/ARCHIVE.md`, `notes/submissions.md`, `scripts/LJ_TRAINING.md`.
