"""Write README.md model cards for every HF model repo from results/all_results.json.

python scripts/make_model_cards.py            -> model_cards/<repo>/README.md
python scripts/make_model_cards.py --upload   -> also uploads each card to its (private) Hub repo
"""
import argparse, json, os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
U = "bakhat125"
res = json.load(open(f"{R}/results/all_results.json"))
M, P = res["models"], res["pairwise"]

CPT_HP = ("| Hyper-parameter | Value |\n|---|---|\n"
          "| Method | full-parameter fine-tuning (no LoRA) |\n"
          "| Precision | fp16 AMP, fp32 master weights |\n"
          "| Optimizer | 8-bit AdamW (bitsandbytes), betas (0.9, 0.95), weight decay 0.1, grad clip 1.0 |\n"
          "| LR schedule | 5e-5 peak, 2 % warm-up, cosine to 10 % of peak |\n"
          "| Sequence length | 1,024 (packed documents, EOS-separated) |\n"
          "| Global batch | 8 micro × 8 accum × 2 GPUs = 128 seq = 131k tokens/step |\n"
          "| Kernels | SDPA attention, Liger fused CE, non-reentrant gradient checkpointing |\n"
          "| Hardware | Kaggle 2× T4 (16 GB), DDP via torchrun |\n| Seed | 42 |\n")
SFT_HP = ("| Hyper-parameter | Value |\n|---|---|\n"
          "| Method | full-parameter fine-tuning (no LoRA) |\n"
          "| Data | `bakhat125/sft-bilingual`: 32,404 train / 1,000 val chat examples (Urdu 14k general, English 10k general, "
          "4.3k translation, 3.5k summarization, 1.5k code-mixed, 100 identity) |\n"
          "| Loss | assistant answer only (prompt masked), incl. `<|im_end|>` |\n"
          "| Epochs / steps | 2 / 866 |\n"
          "| LR schedule | 2e-5 peak, 3 % warm-up, cosine, weight decay 0 |\n"
          "| Global batch | 8 micro × 4 accum × 2 GPUs = 64 conversations |\n"
          "| Max length | 1,024 tokens (no packing) |\n"
          "| Precision / optimizer | fp16 AMP + fp32 master weights, 8-bit AdamW, grad clip 1.0 |\n"
          "| Hardware | Kaggle 2× T4, DDP | \n| Seed | 42 |\n")

INFO = {
    "qwen05b-cpt-main": dict(
        base="Qwen/Qwen2.5-0.5B", kind="CPT",
        desc="Qwen2.5-0.5B after **continual pre-training on 150 M tokens (75 % Urdu / 25 % English replay)**. "
             "A base (non-chat) model: use it for Urdu text continuation or as a starting point for fine-tuning; "
             "the chat model is [`qwen05b-cpt-sft`](https://huggingface.co/bakhat125/qwen05b-cpt-sft).",
        budget="150 M tokens (1,145 steps × 131k), the first 150 M tokens of the shuffled 160 M-token `main` mix (≈ 112.5 M Urdu + 37.5 M English FineWeb-Edu). "
               "Wall clock ≈ 17.5 GPU-hours on 2× T4 over two resumable Kaggle sessions (checkpoint pushed to the Hub every 150 steps)."),
    "qwen05b-cpt-sft": dict(
        base="bakhat125/qwen05b-cpt-main", kind="SFT",
        desc="**Bilingual Urdu–English chat assistant**: `qwen05b-cpt-main` (Urdu continual pre-training) followed by "
             "supervised fine-tuning on 32k bilingual instructions. This is the project's final model.",
        budget="CPT 150 M tokens (see `qwen05b-cpt-main`) + SFT 2 epochs (866 steps, ≈ 27 M tokens seen). SFT wall clock 1.3 h on 2× T4."),
    "qwen05b-sft-direct": dict(
        base="Qwen/Qwen2.5-0.5B", kind="SFT",
        desc="Control model for research question Q2: the **same SFT recipe and data as `qwen05b-cpt-sft`, applied directly "
             "to Qwen2.5-0.5B without Urdu continual pre-training**.",
        budget="SFT 2 epochs (866 steps). Wall clock 1.6 h on 2× T4."),
}
for s in (50, 70, 90):
    INFO[f"qwen05b-cpt-u{s}"] = dict(
        base="Qwen/Qwen2.5-0.5B", kind="CPT",
        desc=f"Ablation model for research question Q1: Qwen2.5-0.5B after continual pre-training on **30 M tokens with "
             f"{s} % Urdu / {100 - s} % English**. Same budget, LR, batch and seed as the other ablations; only the mix differs.",
        budget=f"30 M tokens (229 steps × 131k). Wall clock 3.1 h on 2× T4.")

ROWS = ["Qwen2.5-0.5B", "Qwen2.5-0.5B-Instruct", "qwen05b-cpt-u50", "qwen05b-cpt-u70", "qwen05b-cpt-u90",
        "qwen05b-cpt-main", "qwen05b-sft-direct", "qwen05b-cpt-sft"]


def f(v, d=2):
    return "–" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def ppl_table(me):
    h = ("| Model | Urdu PPL ↓ | Urdu bpb ↓ | English PPL ↓ | HellaSwag | ARC-e | ARC-c | PIQA | WinoGrande | Belebele-urd |\n"
         "|---|---|---|---|---|---|---|---|---|---|\n")
    for n in ROWS:
        m = M.get(n, {})
        if not m.get("urdu_ppl"):
            continue
        name = f"**{n}** (this model)" if n == me else n
        h += (f"| {name} | {f(m.get('urdu_ppl'))} | {f(m.get('urdu_bpb'), 3)} | {f(m.get('english_ppl'))} | "
              + " | ".join(f(m.get(k), 1) for k in ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande", "belebele_urd_Arab"]) + " |\n")
    return h


def gen_table(me):
    h = ("| Model | Judge Urdu | Judge English | QA | Summ. | Transl. | chrF++ en→ur | chrF++ ur→en | Lang. consistency |\n"
         "|---|---|---|---|---|---|---|---|---|\n")
    for n in ROWS:
        m = M.get(n, {})
        if "judge_ur" not in m:
            continue
        name = f"**{n}** (this model)" if n == me else n
        h += (f"| {name} | " + " | ".join(f(m.get(k)) for k in ["judge_ur", "judge_en", "judge_qa", "judge_summarization", "judge_translation"])
              + f" | {f(m.get('chrf_en2ur'), 1)} | {f(m.get('chrf_ur2en'), 1)} | {f(m.get('lang_consistency'))} |\n")
    return h


def pair_table():
    h = "| A vs B | A wins | ties | B wins | Wilcoxon p (per-prompt pointwise scores) |\n|---|---|---|---|---|\n"
    for k, p in P.items():
        a = p["all"]
        h += (f"| {p['model_a'].split('/')[-1]} vs {p['model_b'].split('/')[-1]} | {a['model_a']} | {a['tie']} | "
              f"{a['model_b']} | {p.get('wilcoxon_p', float('nan')):.1e} |\n")
    return h


def card(repo):
    i = INFO[repo]
    use = ("```python\nfrom transformers import AutoModelForCausalLM, AutoTokenizer\n"
           f'tok = AutoTokenizer.from_pretrained("{U}/{repo}")\n'
           f'model = AutoModelForCausalLM.from_pretrained("{U}/{repo}")\n')
    if i["kind"] == "SFT":
        use += ('msgs = [{"role": "system", "content": "You are a helpful bilingual Urdu–English assistant. Reply in the language of the user\'s request."},\n'
                '        {"role": "user", "content": "پاکستان کے بڑے شہروں کے بارے میں بتائیں۔"}]\n'
                'ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")\n'
                'out = model.generate(ids, max_new_tokens=256, repetition_penalty=1.1,\n'
                '                     eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id])\n'
                'print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))\n```\n')
    else:
        use += ('ids = tok("پاکستان کا دارالحکومت", return_tensors="pt").input_ids\n'
                'print(tok.decode(model.generate(ids, max_new_tokens=80, repetition_penalty=1.1)[0]))\n```\n')
    gen = ""
    if i["kind"] == "SFT":
        gen = ("\n### Generation quality (60-prompt bilingual eval set)\n\n"
               "Judge: `gemini-3.5-flash-lite`, temperature 0, score 1–10 = mean of correctness, helpfulness, fluency and "
               "language consistency. 10 prompts per task × language (QA, summarization, translation en→ur / ur→en). "
               "Greedy decoding, repetition penalty 1.1, same English system prompt for every model.\n\n"
               + gen_table(repo) + "\n### Pairwise (randomised A/B order)\n\n" + pair_table())
    return f"""---
language: [ur, en]
license: apache-2.0
base_model: {i['base']}
tags: [urdu, bilingual, qwen2, {'continual-pretraining' if i['kind'] == 'CPT' else 'sft'}]
pipeline_tag: text-generation
---

# {repo}

{i['desc']}

Part of a student project adapting **Qwen2.5-0.5B** into a bilingual Urdu–English assistant on free Kaggle GPUs
(continual pre-training → supervised fine-tuning). Code, notebooks and the full report are in the project repository.
Data provenance, cleaning and licences: see `DATA_CARD.md` in the repository.

## Training

- **Base model:** `{i['base']}`
- **Budget:** {i['budget']}
- **CPT data:** cleaned + deduplicated Urdu corpus of 3.44 GB / 734k documents from Urdu Wikipedia, FineWeb-2 (`urd_Arab`)
  and 58 MB of VOA Urdu news scraped by the team (NFC normalisation, MinHash near-dup removal, held-out val/test splits);
  English replay from FineWeb-Edu.

{SFT_HP if i['kind'] == 'SFT' else CPT_HP}
## Evaluation

Perplexity on the held-out Urdu test split and FineWeb-Edu English text (same tokenizer for all models, so PPL is
comparable; bits-per-byte is tokenizer-independent). English benchmarks via lm-evaluation-harness (0-shot, accuracy
or acc_norm, limit 1000); Urdu: Belebele `urd_Arab`.

{ppl_table(repo)}{gen}
## Usage

{use}
## Limitations

- 0.5 B parameters and a small, free-compute budget (150 M CPT tokens): factual knowledge is shallow and the models
  **hallucinate**, especially on Urdu factual questions; do not use them for advice or facts without checking.
- English is slightly degraded by Urdu CPT (higher English perplexity; small drops on some English benchmarks).
- Translation quality is low (chrF++ < 30); the SFT set has only 4.3k translation pairs.
- The tokenizer was not extended, so Urdu costs ≈ 3.1 tokens per word (vs 1.35 for English), which shortens the
  effective context for Urdu.
- Evaluation uses a single LLM judge on 60 prompts; small differences are within noise (see the Wilcoxon p-values).
- Trained on web text, which may contain social biases and errors.
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--upload", action="store_true"); a = ap.parse_args()
    for repo in INFO:
        d = f"{R}/model_cards/{repo}"; os.makedirs(d, exist_ok=True)
        open(f"{d}/README.md", "w").write(card(repo))
        print("wrote", d)
        if a.upload:
            from huggingface_hub import HfApi
            HfApi().upload_file(path_or_fileobj=f"{d}/README.md", path_in_repo="README.md", repo_id=f"{U}/{repo}",
                                commit_message="Add model card")
            print("  uploaded")
