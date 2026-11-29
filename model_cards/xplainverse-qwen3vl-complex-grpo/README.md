---
license: apache-2.0
library_name: peft
pipeline_tag: image-text-to-text
tags:
  - xplainverse
  - qwen3-vl
  - lora
  - grpo
  - deepfake
  - explanation
datasets:
  - Abhijeet8901/XPlainVerse
base_model: Qwen/Qwen3-VL-8B-Instruct
base_model_relation: adapter
---

# XPlainVerse Pass-2 — complex explanation (GRPO)

LoRA adapter on [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) for **Task 2** of the [ACM MM 2026 XPlainVerse](https://explainable-deepfake-detection.github.io/) challenge: given an image and a detector verdict, produce a grounded technical explanation and a final `Verdict: real|fake` line.

This checkpoint is the production **complex_explanation** model (CodaBench submission 801131). It continues from [theluka2/xplainverse-qwen3vl-complex-sft](https://huggingface.co/theluka2/xplainverse-qwen3vl-complex-sft).

| | |
|---|---|
| **Inputs** | RGB image + user prompt conditioned on Pass-1 label (`real` or `fake`) |
| **Output** | Multi-sentence forensic paragraph ending with `Verdict: real` or `Verdict: fake` |
| **Base model** | Qwen3-VL-8B-Instruct |
| **Adapter** | LoRA r=16, α=32 (language model only; vision frozen) |
| **Files** | `adapter_model.safetensors`, `adapter_config.json`, `prompt_v2.txt` |

References: Dragar, Peer, Štruc, Batagelj — *Metric-Aligned Group Relative Policy Optimization for Explainable Deepfake Detection* (MRAC '26), [10.1145/3840474.3840547](https://doi.org/10.1145/3840474.3840547). Code: [TheLukaDragar/XPlainVerse-ACMChallenge](https://github.com/TheLukaDragar/XPlainVerse-ACMChallenge).

## Model description

The adapter is trained with Group Relative Policy Optimization (GRPO) on XPlainVerse training images. The user prompt states that an upstream detector has already classified the image; the model writes evidence aligned with that label. Wording matches training and evaluation (`prompt_v2.txt` in this repository).

## Training

| Setting | Value |
|---|---|
| Dataset | [Abhijeet8901/XPlainVerse](https://huggingface.co/datasets/Abhijeet8901/XPlainVerse) train split |
| JSONL | `train_grpo.jsonl` (from `train_vlm_v2.jsonl` via `build_grpo_jsonl.py`) |
| Initialization | SFT adapter checkpoint-1655 |
| Reward | `0.7 × BERTScore-F1(complex)` + `0.3 × verdict/format` (see `grpo_reward.py`) |
| GRPO | 8 rollouts/sample, KL β=0.001, LR 1e-6, 1 epoch → step 26400 |

## User prompts

Select the prompt from the detector label. Full text is in **`prompt_v2.txt`** (`VLM_USER_PROMPT_HYPOTHETICAL_FAKE` / `VLM_USER_PROMPT_HYPOTHETICAL_REAL`). Summaries:

- **Fake:** forensic paragraph (4–6 regions, “Most notably” / “Additionally”), then `Verdict: fake`.
- **Real:** short plain-language paragraph (1–3 sentences), then `Verdict: real`.

Both open with: *FORENSIC ANALYSIS — a separate AI-generated-content detector has determined this image is FAKE|REAL.*

## Usage

`pass1_label` must be `"fake"` or `"real"` from your detector (not from this model).

```python
import re
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image
from peft import PeftModel
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

REPO = "theluka2/xplainverse-qwen3vl-complex-grpo"
BASE = "Qwen/Qwen3-VL-8B-Instruct"
SECTION = re.compile(r"^===\s*(.+?)\s*===\s*$")


def load_prompt_section(prompt_path: Path, section: str) -> str:
    current = None
    buf: list[str] = []
    sections: dict[str, str] = {}
    for line in prompt_path.read_text(encoding="utf-8").splitlines():
        m = SECTION.match(line)
        if m:
            name = m.group(1).strip()
            if current is not None:
                sections[current] = "\n".join(buf).strip()
            current = None if name.upper() == "END" else name
            buf = []
            continue
        if current is not None:
            buf.append(line)
    if current is not None:
        sections[current] = "\n".join(buf).strip()
    return sections[section]


prompt_path = Path(
    hf_hub_download(REPO, "prompt_v2.txt", local_dir=".")
)
pass1_label = "fake"  # or "real"
key = (
    "VLM_USER_PROMPT_HYPOTHETICAL_FAKE"
    if pass1_label == "fake"
    else "VLM_USER_PROMPT_HYPOTHETICAL_REAL"
)
prompt_text = load_prompt_section(prompt_path, key)

model = Qwen3VLForConditionalGeneration.from_pretrained(
    BASE, torch_dtype="bfloat16", device_map="auto"
)
model = PeftModel.from_pretrained(model, REPO)
processor = AutoProcessor.from_pretrained(BASE)

image = Image.open("image.jpg").convert("RGB")
messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt_text},
    ],
}]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt",
).to(model.device)
generated = model.generate(**inputs, max_new_tokens=512)
print(processor.batch_decode(generated, skip_special_tokens=True)[0])
```

## Citation

```bibtex
@inproceedings{dragar2026xplainverse,
  author    = {Dragar, Luka and Peer, Vitomir and {\v{S}}truc, Vitomir and Batagelj, Bla{\v{z}}},
  title     = {Metric-Aligned Group Relative Policy Optimization for Explainable Deepfake Detection},
  booktitle = {Proceedings of the 19th ACM International Conference on Multimedia Retrieval (MRAC '26)},
  year      = {2026},
  doi       = {10.1145/3840474.3840547}
}
```

## License

Apache-2.0 (adapter). Qwen3-VL-8B-Instruct uses the Qwen license.