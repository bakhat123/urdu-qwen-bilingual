# Urdu–English bilingual Qwen2.5-0.5B

**Authors:** Muhammad Bakhat Nasar, Aqib Ramzan

We adapt `Qwen/Qwen2.5-0.5B` into a bilingual Urdu–English assistant in two steps:
- **Continual pre-training (CPT):** on a 3.4 GB cleaned Urdu corpus, with 25% English replay.
- **Supervised fine-tuning (SFT):** on 33k bilingual instructions.

The method is full-parameter fine-tuning (no LoRA) in fp16 AMP with fp32 master weights on Kaggle T4 x2 (DDP).

The project answers to the following two research questions:
- **Q1:** how much English replay is needed? Ablations u50 / u70 / u90 at a fixed 30M-token budget.
- **Q2:** does CPT before SFT help, compared with SFT directly on the base model?

| Document | Content |
|---|---|
| [DATA_CARD.md](DATA_CARD.md) | sources, licences, cleaning/dedup statistics, mixes, SFT data, biases |
| [report/TRACKS.md](report/TRACKS.md) | 2-person work split and the run log |
| [report/report.pdf](report/report.pdf) | final report, 6 pages (source `report/report.md`, figures in `report/figures/`, build with `python report/build_pdf.py`) |
| `model_cards/` | the README.md uploaded to each HF model repo (`python scripts/make_model_cards.py --upload`) |
| `results/` | corpus/mix stats, PPL, lm-eval, judge and chrF++ tables |

## Results (details in the report and `results/tables.md`)

| Model | Urdu PPL | English PPL | Judge UR / EN (1–10) | chrF++ en→ur / ur→en | Lang. consistency |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 12.14 | 13.16 | 1.80 / 5.24 | 3.3 / 2.2 | 0.73 |
| Qwen2.5-0.5B-Instruct | 12.91 | 13.84 | 3.13 / 6.38 | 8.1 / 21.5 | 0.80 |
| qwen05b-cpt-main | **3.64** | 13.89 | – | – | – |
| qwen05b-sft-direct | 7.23 | 15.15 | 4.22 / 6.58 | 15.8 / 25.7 | 0.92 |
| **qwen05b-cpt-sft** | 4.05 | 15.70 | **5.66 / 7.27** | **29.2 / 50.0** | **0.97** |

- **Q1:** going from u50 to u90 lowers Urdu PPL 5.01 → 4.61 but raises English PPL 13.55 → 14.01. We chose 75/25.
- **Q2:** CPT→SFT beats SFT-direct. Its SFT validation loss is 1.213 vs 1.312, and the per-prompt judge-score
  difference is significant (Wilcoxon p = 3×10⁻⁴). In pairwise judging it wins 16, ties 33 and loses 11 against
  SFT-direct, and wins 15–2 against Qwen-Instruct on Urdu prompts.

## Hugging Face repositories (user `bakhat125`; `qwen05b-cpt-main` and `qwen05b-cpt-sft` are public, the rest private)

| Repo | Type | Content |
|---|---|---|
| `urdu-scraped-voa` | dataset | our VOA Urdu scrape (58 MB raw), used only as N1 input |
| `urdu-corpus-clean` | dataset | cleaned + deduplicated Urdu train/validation/test |
| `cpt-packed` | dataset | 1024-token packed blocks; configs `u50 u70 u90 u100 main urdu_val en_val` |
| `en-val-text` | dataset | 2,000 held-out English docs for English PPL |
| `sft-bilingual` | dataset | SFT train/validation (prompt/completion chat format) |
| `qwen05b-cpt-u50`, `-u70`, `-u90` | model | Q1 ablations (30M tokens each) |
| `qwen05b-cpt-main` | model | CPT on 150M tokens (75% Urdu / 25% English) |
| `qwen05b-sft-direct` | model | SFT on the base model |
| `qwen05b-cpt-sft` | model | SFT on `qwen05b-cpt-main` (final model) |
| `eval-results` | dataset | PPL, lm-eval, generated answers |

## Layout

```
scripts/   scrape_urdu.py upload_scraped.py normalize.py clean_filter.py dedup.py split.py fertility.py
           build_corpus.py (N1) tokenize_pack.py (N2) build_sft.py (N4)
train/     callbacks.py cpt.py sft.py        # resumable: checkpoints -> <repo>/last-checkpoint on the Hub
eval/      perplexity.py generate_answers.py lm_eval_summary.py llm_judge.py metrics.py
           lang_consistency.py failure_cases.py prompts/eval_prompts.jsonl (60 prompts)
demo/      app.py                            # Gradio chat, model dropdown
kaggle/    build_notebooks.py kstatus.sh     # generates notebooks/ and the Kaggle kernel folders
notebooks/ N0 … N6 (generated, self-contained: every script is embedded with %%writefile)
```

## How to reproduce

1. **Setup.**
   ```bash
   python -m venv .venv && .venv/bin/pip install -r requirements.txt
   ```
   You also need:
   - `hf auth login`
   - a Kaggle API token
   - a private Kaggle dataset `<kaggle_user>/hf-token-private` with one file `token`. Kaggle does not attach secrets to API-pushed kernels.
   - Edit `config.json` (`hf_user`, `kaggle_user`).
2. **Scrape (local PC, ~7 h at 1.5 s/request).**
   ```bash
   python scripts/scrape_urdu.py --out data/scraped_voa_urdu.jsonl --target_mb 58
   python scripts/upload_scraped.py <hf_user>
   ```
3. **Generate the notebooks:** `python kaggle/build_notebooks.py a` (and `b` for a second account). Push each one with:
   ```bash
   kaggle kernels push -p kaggle/kernels/<slug> [--accelerator NvidiaTeslaT4]
   ```

   | Order | Notebook | Hardware | Time (measured) |
   |---|---|---|---|
   | 1 | `N1_data_urdu` — download, clean, dedup, split, push corpus | CPU | 51 min |
   | 2 | `N2_mix_tokenize` — English replay, mixes, packing | CPU | 25 min |
   | 3 | `N4_sft_data` — SFT mixture + decontamination | CPU | ~20 min |
   | 4 | `N3_cpt_ablations` — u50, u70, u90 (30M tokens each) | T4 x2 | ~3.1 h each |
   | 5 | `N3_cpt_main` — 150M tokens; re-run the notebook to resume after 12 h | T4 x2 | 17.5 h (2 sessions) |
   | 6 | `N5_sft_direct` — SFT from the base | T4 x2 | 1.6 h |
   | 7 | `N5_cpt_sft` — SFT from cpt-main | T4 x2 | 1.3 h |
   | 8 | `N6a_eval_pre`, `N6c_lmeval_pre`, `N6d_eval_abl`, `N6b_eval_post` — PPL/bpb, lm-eval, answers to the 60 prompts | T4 x2 | ~1–1.5 h each |

   Every GPU notebook is **resumable**: a checkpoint (weights + optimizer + RNG) is uploaded to `<repo>/last-checkpoint` every 150 (CPT) or 300 (SFT) steps, and re-running the notebook continues from it.
4. **Judge + metrics (local).** These need a Gemini API key in `~/.config/gemini_api_key`. The judge model is `gemini-3.5-flash-lite`; override it with `JUDGE_MODEL`.
   ```bash
   python eval/llm_judge.py point answers/answers_<model>.jsonl results/judge/point_<model>.jsonl   # x4 models
   python eval/llm_judge.py pair answers/answers_qwen05b-cpt-sft.jsonl answers/answers_qwen05b-sft-direct.jsonl results/judge/pair_cpt-sft_vs_sft-direct.jsonl
   python eval/llm_judge.py pair answers/answers_qwen05b-cpt-sft.jsonl answers/answers_Qwen2.5-0.5B-Instruct.jsonl results/judge/pair_cpt-sft_vs_instruct.jsonl
   cd eval && python metrics.py --answers ../results/eval/answers --judged ../results/judge \
       --ppl '../results/eval/ppl_*.jsonl' --lmeval '../results/eval/lm_eval_summary_*.json' --out ../results && cd ..
   (cd eval && python failure_cases.py ../results/judge/point_*.jsonl > ../results/failure_cases.md)
   python scripts/make_plots.py            # report/figures/*.png (needs results/logs/<run>/log_history.json from each repo)
   python scripts/make_human_check.py      # blind 20-response sheet for the human-vs-judge check; --score afterwards
   python scripts/make_model_cards.py      # model_cards/<repo>/README.md (add --upload to push)
   ```
5. **Demo.**
   ```bash
   HF_USER=<hf_user> python demo/app.py
   ```
   It runs on CPU (tested with Gradio 6.34 and torch 2.16 CPU: about 2.5 s for a short reply once the model is
   downloaded) and needs an HF login while the repos are private.


### Kaggle notebooks (private; the code is identical to `notebooks/`)

| Step | Kaggle notebook |
|---|---|
| N0 environment check / speed sweep | https://www.kaggle.com/code/bakhatnasar/urdu-qwen-n0-env-check · https://www.kaggle.com/code/bakhatnasar/urdu-qwen-n0b-speed |
| N1 corpus | https://www.kaggle.com/code/bakhatnasar/urdu-qwen-n1-data-urdu |
| N2 mixes + packing | https://www.kaggle.com/code/bakhatnasar/urdu-qwen-n2-mix-tokenize |
| N3 CPT ablations (u50/u70/u90) | https://www.kaggle.com/code/khalaa/urdu-qwen-n3-cpt-ablations |
| N3 CPT main | https://www.kaggle.com/code/bakhatnasar/urdu-qwen-n3-cpt-main |
| N4 SFT data | https://www.kaggle.com/code/bakhatnasar/urdu-qwen-n4-sft-data |
| N5 SFT-direct / CPT→SFT | https://www.kaggle.com/code/khalaa/urdu-qwen-n5-sft-direct · https://www.kaggle.com/code/khalaa/urdu-qwen-n5-cpt-sft |
| N6 evaluation | https://www.kaggle.com/code/khalaa/urdu-qwen-n6a-eval-pre · https://www.kaggle.com/code/khalaa/urdu-qwen-n6c-lmeval-pre · https://www.kaggle.com/code/khalaa/urdu-qwen-n6d-eval-abl · https://www.kaggle.com/code/khalaa/urdu-qwen-n6b-eval-post |

## Training setup

| | CPT | SFT |
|---|---|---|
| Method | full fine-tuning | full fine-tuning, loss on assistant tokens only |
| Precision | fp16 AMP, fp32 master weights; SDPA attention; Liger fused CE | same |
| Optimizer | 8-bit AdamW (bitsandbytes), β=(0.9, 0.95), wd 0.1, clip 1.0 | 8-bit AdamW, default β, wd 0 |
| LR | 5e-5, cosine to 10%, 2% warmup | 2e-5, cosine, 3% warmup |
| Batch | 8 × 8 accum × 2 GPUs × 1024 tokens = 131k tokens/step | 8 × 4 accum × 2 GPUs (sequences ≤ 1024), 2 epochs |
| Throughput | 2,730 tokens/s (≈48 s/step) | ≈5.8 s/step |
| Memory savers | gradient checkpointing (non-reentrant) | same |
