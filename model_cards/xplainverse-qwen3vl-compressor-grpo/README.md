---
license: apache-2.0
library_name: peft
pipeline_tag: text-generation
tags:
  - xplainverse
  - qwen3-vl
  - lora
  - grpo
  - simplification
datasets:
  - Abhijeet8901/XPlainVerse
base_model: Qwen/Qwen3-VL-8B-Instruct
base_model_relation: adapter
---

# XPlainVerse — simple explanation compressor (GRPO)

Text-only LoRA on [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct). Maps a **complex** forensic paragraph to a **simple** explanation (≤35 words, plain language) for fake images in the XPlainVerse challenge.

Production **simple_explanation** checkpoint (CodaBench 801131). Continues from [theluka2/xplainverse-qwen3vl-compressor-sft](https://huggingface.co/theluka2/xplainverse-qwen3vl-compressor-sft).

| | |
|---|---|
| **Input** | User message: fixed task prefix + complex explanation text |
| **Output** | One or two short sentences |
| **Scope** | Fake images only; for real images the challenge copies complex → simple |
| **Adapter** | LoRA r=16, α=32, checkpoint step **4800** |

Paper: MRAC '26, [10.1145/3840474.3840547](https://doi.org/10.1145/3840474.3840547). Code: [TheLukaDragar/XPlainVerse-ACMChallenge](https://github.com/TheLukaDragar/XPlainVerse-ACMChallenge).

## Training

| Setting | Value |
|---|---|
| Dataset | XPlainVerse train, fake rows |
| JSONL | `train_compressor_grpo.jsonl` |
| Initialization | SFT compressor checkpoint-10000 |
| Reward | `0.7 × BERTScore(simple)` + `0.3 × SLE_norm` (`compressor_reward.py`) |
| GRPO | 8 rollouts, KL β=0.04, LR 1e-6 |

## User prompt

Prefix (append the complex explanation immediately after `Explanation:`):

```
TASK: Rewrite the explanation below in plain everyday language so a
non-expert immediately understands why the image looks fake. Use one
or two short sentences, no more than ~35 words. Keep the single most
important visual reason and the main object it refers to. Do not
introduce new facts. Avoid technical vocabulary such as "artifact",
"synthesis", "inconsistency", "generation", "synthetic", or
"anatomical".

Explanation:
```

## Usage

```python
from peft import PeftModel
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

PREFIX = """TASK: Rewrite the explanation below in plain everyday language so a
non-expert immediately understands why the image looks fake. Use one
or two short sentences, no more than ~35 words. Keep the single most
important visual reason and the main object it refers to. Do not
introduce new facts. Avoid technical vocabulary such as "artifact",
"synthesis", "inconsistency", "generation", "synthetic", or
"anatomical".

Explanation:
"""

model = Qwen3VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3-VL-8B-Instruct", torch_dtype="bfloat16", device_map="auto"
)
model = PeftModel.from_pretrained(model, "theluka2/xplainverse-qwen3vl-compressor-grpo")
processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")

complex_text = "..."  # from Pass-2
messages = [{"role": "user", "content": PREFIX + complex_text}]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt",
).to(model.device)
out = model.generate(**inputs, max_new_tokens=80)
print(processor.batch_decode(out, skip_special_tokens=True)[0])
```

## License

Apache-2.0 (adapter). Qwen3-VL-8B-Instruct uses the Qwen license.