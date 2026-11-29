---
license: apache-2.0
library_name: peft
pipeline_tag: text-generation
tags:
  - xplainverse
  - qwen3-vl
  - lora
  - simplification
datasets:
  - Abhijeet8901/XPlainVerse
base_model: Qwen/Qwen3-VL-8B-Instruct
base_model_relation: adapter
---

# XPlainVerse — simple explanation compressor (SFT)

Supervised fine-tuning for the XPlainVerse **simple_explanation** field. Text-only LoRA on [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct): complex paragraph → short plain-language sentence.

Deployed weights: [theluka2/xplainverse-qwen3vl-compressor-grpo](https://huggingface.co/theluka2/xplainverse-qwen3vl-compressor-grpo).

| | |
|---|---|
| **Training pairs** | GT complex → GT simple (fake train rows) |
| **Adapter** | LoRA r=16, α=32, step **10000** |
| **Inference** | No image; user message = compressor prefix + complex text |

Paper: MRAC '26, [10.1145/3840474.3840547](https://doi.org/10.1145/3840474.3840547). Code: [TheLukaDragar/XPlainVerse-ACMChallenge](https://github.com/TheLukaDragar/XPlainVerse-ACMChallenge).

## Training

Built with `dataset/build_swift_jsonl_v2.py` (compressor JSONL). Real training rows are omitted because organizer simple text equals complex for real images.

## User prompt

Same prefix as the GRPO model; see [theluka2/xplainverse-qwen3vl-compressor-grpo](https://huggingface.co/theluka2/xplainverse-qwen3vl-compressor-grpo#user-prompt).

## Usage

```python
from peft import PeftModel
from transformers import Qwen3VLForConditionalGeneration

model = Qwen3VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3-VL-8B-Instruct", torch_dtype="bfloat16", device_map="auto"
)
model = PeftModel.from_pretrained(model, "theluka2/xplainverse-qwen3vl-compressor-sft")
```

## License

Apache-2.0 (adapter). Qwen3-VL-8B-Instruct uses the Qwen license.