---
license: apache-2.0
library_name: peft
pipeline_tag: image-text-to-text
tags:
  - xplainverse
  - qwen3-vl
  - lora
  - deepfake
  - explanation
datasets:
  - Abhijeet8901/XPlainVerse
base_model: Qwen/Qwen3-VL-8B-Instruct
base_model_relation: adapter
---

# XPlainVerse Pass-2 — complex explanation (SFT)

Supervised fine-tuning stage for the XPlainVerse **complex_explanation** task. LoRA on [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct): image in, grounded forensic text out, with the label embedded in the user prompt.

The submitted model is the GRPO continuation: [theluka2/xplainverse-qwen3vl-complex-grpo](https://huggingface.co/theluka2/xplainverse-qwen3vl-complex-grpo).

| | |
|---|---|
| **Inputs** | RGB image + label-conditioned prompt (`prompt_v2.txt`) |
| **Target** | Ground-truth `complex_explanation` + `Verdict: {label}` |
| **Adapter** | LoRA r=16, α=32 on the language model; vision tower frozen |
| **Files** | `adapter_model.safetensors`, `prompt_v2.txt` |

Paper: MRAC '26, [10.1145/3840474.3840547](https://doi.org/10.1145/3840474.3840547). Code: [TheLukaDragar/XPlainVerse-ACMChallenge](https://github.com/TheLukaDragar/XPlainVerse-ACMChallenge).

## Training

| Setting | Value |
|---|---|
| Dataset | [Abhijeet8901/XPlainVerse](https://huggingface.co/datasets/Abhijeet8901/XPlainVerse) train |
| Builder | `dataset/build_swift_jsonl_v2.py` → `train_vlm_v2.jsonl` |
| Prompts | `prompt_v2.txt` (primary + hypothetical fake/real, mixed ~50% hypothetical) |
| Filtering | Fake complex refs kept if ≥3 sentences and ≥80 words |
| Schedule | 1 epoch, effective batch 32 (4×GPU), LR 1.5e-4, checkpoint at step **1655** |
| Validation | `val_vlm_v2.jsonl` subset |

## Usage

Same procedure as the GRPO model; set `REPO = "theluka2/xplainverse-qwen3vl-complex-sft"`.
Full copy-paste example: [complex-grpo model card — Usage](https://huggingface.co/theluka2/xplainverse-qwen3vl-complex-grpo#usage).

## License

Apache-2.0 (adapter). Qwen3-VL-8B-Instruct uses the Qwen license.