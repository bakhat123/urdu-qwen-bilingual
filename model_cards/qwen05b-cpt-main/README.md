---
language: [ur, en]
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B
tags: [urdu, bilingual, qwen2, continual-pretraining]
pipeline_tag: text-generation
---

# qwen05b-cpt-main

Qwen2.5-0.5B after **continual pre-training on 150 M tokens (75 % Urdu / 25 % English replay)**. A base (non-chat) model: use it for Urdu text continuation or as a starting point for fine-tuning; the chat model is [`qwen05b-cpt-sft`](https://huggingface.co/bakhat125/qwen05b-cpt-sft).

Part of a student project adapting **Qwen2.5-0.5B** into a bilingual Urdu–English assistant on free Kaggle GPUs
(continual pre-training → supervised fine-tuning). Code, notebooks and the full report are in the project repository.
Data provenance, cleaning and licences: see `DATA_CARD.md` in the repository.

## Training

- **Base model:** `Qwen/Qwen2.5-0.5B`
- **Budget:** 150 M tokens (1,145 steps × 131k), the first 150 M tokens of the shuffled 160 M-token `main` mix (≈ 112.5 M Urdu + 37.5 M English FineWeb-Edu). Wall clock ≈ 17.5 GPU-hours on 2× T4 over two resumable Kaggle sessions (checkpoint pushed to the Hub every 150 steps).
- **CPT data:** cleaned + deduplicated Urdu corpus of 3.44 GB / 734k documents from Urdu Wikipedia, FineWeb-2 (`urd_Arab`)
  and 58 MB of VOA Urdu news scraped by the team (NFC normalisation, MinHash near-dup removal, held-out val/test splits);
  English replay from FineWeb-Edu.

| Hyper-parameter | Value |
|---|---|
| Method | full-parameter fine-tuning (no LoRA) |
| Precision | fp16 AMP, fp32 master weights |
| Optimizer | 8-bit AdamW (bitsandbytes), betas (0.9, 0.95), weight decay 0.1, grad clip 1.0 |
| LR schedule | 5e-5 peak, 2 % warm-up, cosine to 10 % of peak |
| Sequence length | 1,024 (packed documents, EOS-separated) |
| Global batch | 8 micro × 8 accum × 2 GPUs = 128 seq = 131k tokens/step |
| Kernels | SDPA attention, Liger fused CE, non-reentrant gradient checkpointing |
| Hardware | Kaggle 2× T4 (16 GB), DDP via torchrun |
| Seed | 42 |

## Evaluation

Perplexity on the held-out Urdu test split and FineWeb-Edu English text (same tokenizer for all models, so PPL is
comparable; bits-per-byte is tokenizer-independent). English benchmarks via lm-evaluation-harness (0-shot, accuracy
or acc_norm, limit 1000); Urdu: Belebele `urd_Arab`.

| Model | Urdu PPL ↓ | Urdu bpb ↓ | English PPL ↓ | HellaSwag | ARC-e | ARC-c | PIQA | WinoGrande | Belebele-urd |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 12.14 | 1.335 | 13.16 | 49.4 | 59.4 | 32.2 | 70.6 | 57.3 | 23.7 |
| Qwen2.5-0.5B-Instruct | 12.91 | 1.367 | 13.84 | 51.0 | 59.7 | 33.6 | 70.6 | 56.6 | 28.6 |
| qwen05b-cpt-u50 | 5.01 | 0.861 | 13.55 | 50.5 | 62.4 | 31.6 | 70.1 | 57.3 | 25.8 |
| qwen05b-cpt-u70 | 4.79 | 0.837 | 13.66 | 48.0 | 60.5 | 31.8 | 69.6 | 57.4 | 25.0 |
| qwen05b-cpt-u90 | 4.61 | 0.817 | 14.01 | 47.4 | 60.1 | 31.5 | 68.8 | 57.5 | 24.0 |
| **qwen05b-cpt-main** (this model) | 3.64 | 0.691 | 13.89 | 48.1 | 62.9 | 32.2 | 70.1 | 56.5 | 28.6 |
| qwen05b-sft-direct | 7.23 | 1.057 | 15.15 | 50.1 | 58.7 | 33.2 | 70.9 | 56.9 | 35.0 |
| qwen05b-cpt-sft | 4.05 | 0.748 | 15.70 | 49.7 | 60.3 | 32.8 | 69.6 | 55.8 | 32.6 |

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("bakhat125/qwen05b-cpt-main")
model = AutoModelForCausalLM.from_pretrained("bakhat125/qwen05b-cpt-main")
ids = tok("پاکستان کا دارالحکومت", return_tensors="pt").input_ids
print(tok.decode(model.generate(ids, max_new_tokens=80, repetition_penalty=1.1)[0]))
```

## Limitations

- 0.5 B parameters and a small, free-compute budget (150 M CPT tokens): factual knowledge is shallow and the models
  **hallucinate**, especially on Urdu factual questions; do not use them for advice or facts without checking.
- English is slightly degraded by Urdu CPT (higher English perplexity; small drops on some English benchmarks).
- Translation quality is low (chrF++ < 30); the SFT set has only 4.3k translation pairs.
- The tokenizer was not extended, so Urdu costs ≈ 3.1 tokens per word (vs 1.35 for English), which shortens the
  effective context for Urdu.
- Evaluation uses a single LLM judge on 60 prompts; small differences are within noise (see the Wilcoxon p-values).
- Trained on web text, which may contain social biases and errors.
