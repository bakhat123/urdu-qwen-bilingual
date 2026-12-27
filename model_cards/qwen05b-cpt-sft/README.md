---
language: [ur, en]
license: apache-2.0
base_model: bakhat125/qwen05b-cpt-main
tags: [urdu, bilingual, qwen2, sft]
pipeline_tag: text-generation
---

# qwen05b-cpt-sft

**Bilingual Urdu–English chat assistant**: `qwen05b-cpt-main` (Urdu continual pre-training) followed by supervised fine-tuning on 32k bilingual instructions. This is the project's final model.

Part of a student project adapting **Qwen2.5-0.5B** into a bilingual Urdu–English assistant on free Kaggle GPUs
(continual pre-training → supervised fine-tuning). Code, notebooks and the full report are in the project repository.
Data provenance, cleaning and licences: see `DATA_CARD.md` in the repository.

## Training

- **Base model:** `bakhat125/qwen05b-cpt-main`
- **Budget:** CPT 150 M tokens (see `qwen05b-cpt-main`) + SFT 2 epochs (866 steps, ≈ 27 M tokens seen). SFT wall clock 1.3 h on 2× T4.
- **CPT data:** cleaned + deduplicated Urdu corpus of 3.44 GB / 734k documents from Urdu Wikipedia, FineWeb-2 (`urd_Arab`)
  and 58 MB of VOA Urdu news scraped by the team (NFC normalisation, MinHash near-dup removal, held-out val/test splits);
  English replay from FineWeb-Edu.

| Hyper-parameter | Value |
|---|---|
| Method | full-parameter fine-tuning (no LoRA) |
| Data | `bakhat125/sft-bilingual`: 32,404 train / 1,000 val chat examples (Urdu 14k general, English 10k general, 4.3k translation, 3.5k summarization, 1.5k code-mixed, 100 identity) |
| Loss | assistant answer only (prompt masked), incl. `<|im_end|>` |
| Epochs / steps | 2 / 866 |
| LR schedule | 2e-5 peak, 3 % warm-up, cosine, weight decay 0 |
| Global batch | 8 micro × 4 accum × 2 GPUs = 64 conversations |
| Max length | 1,024 tokens (no packing) |
| Precision / optimizer | fp16 AMP + fp32 master weights, 8-bit AdamW, grad clip 1.0 |
| Hardware | Kaggle 2× T4, DDP | 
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
| qwen05b-cpt-main | 3.64 | 0.691 | 13.89 | 48.1 | 62.9 | 32.2 | 70.1 | 56.5 | 28.6 |
| qwen05b-sft-direct | 7.23 | 1.057 | 15.15 | 50.1 | 58.7 | 33.2 | 70.9 | 56.9 | 35.0 |
| **qwen05b-cpt-sft** (this model) | 4.05 | 0.748 | 15.70 | 49.7 | 60.3 | 32.8 | 69.6 | 55.8 | 32.6 |

### Generation quality (60-prompt bilingual eval set)

Judge: `gemini-3.5-flash-lite`, temperature 0, score 1–10 = mean of correctness, helpfulness, fluency and language consistency. 10 prompts per task × language (QA, summarization, translation en→ur / ur→en). Greedy decoding, repetition penalty 1.1, same English system prompt for every model.

| Model | Judge Urdu | Judge English | QA | Summ. | Transl. | chrF++ en→ur | chrF++ ur→en | Lang. consistency |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 1.80 | 5.24 | 3.95 | 5.44 | 1.18 | 3.3 | 2.2 | 0.73 |
| Qwen2.5-0.5B-Instruct | 3.13 | 6.38 | 5.24 | 5.39 | 3.64 | 8.1 | 21.5 | 0.80 |
| qwen05b-sft-direct | 4.22 | 6.58 | 5.44 | 7.08 | 3.67 | 15.8 | 25.7 | 0.92 |
| **qwen05b-cpt-sft** (this model) | 5.66 | 7.27 | 5.69 | 7.59 | 6.11 | 29.2 | 50.0 | 0.97 |

### Pairwise (randomised A/B order)

| A vs B | A wins | ties | B wins | Wilcoxon p (per-prompt pointwise scores) |
|---|---|---|---|---|
| qwen05b-cpt-sft vs Qwen2.5-0.5B-Instruct | 24 | 22 | 14 | 1.7e-05 |
| qwen05b-cpt-sft vs qwen05b-sft-direct | 16 | 33 | 11 | 3.1e-04 |

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("bakhat125/qwen05b-cpt-sft")
model = AutoModelForCausalLM.from_pretrained("bakhat125/qwen05b-cpt-sft")
msgs = [{"role": "system", "content": "You are a helpful bilingual Urdu–English assistant. Reply in the language of the user's request."},
        {"role": "user", "content": "پاکستان کے بڑے شہروں کے بارے میں بتائیں۔"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
out = model.generate(ids, max_new_tokens=256, repetition_penalty=1.1,
                     eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id])
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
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
