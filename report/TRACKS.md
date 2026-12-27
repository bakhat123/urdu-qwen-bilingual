# Team split (2 people, 2 Kaggle accounts)

| Track | Pipeline work | Report sections |
|---|---|---|
| **A** — data / CPT / PPL / DATA_CARD | N1 corpus (VOA scrape, clean, dedup, split), N2 mixes + tokenize, N3 CPT ablations + main, perplexity / bpb, `DATA_CARD.md` | 2 Data (sources, cleaning table, fertility, CPT mixes) · 3 Method & compute (CPT) · 4 Results: CPT loss curves + PPL table · 5 Ablation **Q1** |
| **B** — SFT / eval / judge / Gradio / model cards | N4 SFT data, N5 SFT-direct + CPT→SFT, N6 answers + lm-eval, Gemini judge (pointwise + pairwise), chrF / language consistency, Gradio demo, HF model cards | 2 Data (SFT mix, eval set, decontamination) · 3 Method (SFT) · 4 Results: judge, pairwise, chrF, benchmarks · 5 Ablation **Q2** · 6 Failure analysis |
| Shared | — | 1 Introduction · 7 Limitations & future work · 8 Appendix |

## Compute plan (Plan 2, deadline ≈ 2 days)

Throughput (measured, T4 x2, micro 8 × accum 8 × 2 GPUs = 131k tokens/step): **2,730 tok/s ≈ 9.8 M tokens / GPU-hour**.

| Kaggle account | Jobs (in order) | Budget | Est. GPU time |
|---|---|---|---|
| A `bakhatnasar` | SFT debug (masking check) → **CPT-main** (2 resumable sessions) → **N6 eval** | main 150 M tokens (75 % ur / 25 % en) | ~0.3 + 16 + 3–4 h |
| B `khalaa` | **SFT-direct** (while N1/N2 run) → **CPT ablations u50/u70/u90** → **CPT→SFT** (after CPT-main) | 3 × 30 M tokens; SFT ~30 k × 2 epochs | ~2.5 + 10 + 2.5 h |
| CPU (no quota) | N1 corpus, N2 mixes, N4 SFT data | — | — |

Quota at start (2026-12-26 01:20 PKT): A 29.2 h left, B 30 h left; both refresh 2026-12-26 00:00 UTC.

## Overnight timeline (estimates, PKT) — quota resets 2026-12-26 05:00 PKT (00:00 UTC) on both accounts

| When (PKT) | bakhatnasar (A) | khalaa (B) | PC / CPU |
|---|---|---|---|
| Dec 26 01:30–02:00 | SFT 20-step masking check | — | scraper running (27 MB) |
| 02:00–~05:00 | idle (waits for data) | **SFT-direct** (~1,013 steps) | N1 cleaning Wikipedia + FineWeb-2 |
| ~05:10 | — | — | scraper hits 58 MB → auto-upload + COMPLETE → N1 continues |
| 05:00 | quota reset → 30 h | quota reset → 30 h | (running sessions are not interrupted) |
| ~07:00–08:30 | — | — | N2 mixes + packing (CPU) |
| ~08:45–09:15 | CPT 20-step debug on real data | — | — |
| ~09:15–~20:30 | **CPT-main session 1** (stops itself at 11.3 h) | **Ablations u50 → u70 → u90** (~10 h) | — |
| ~20:30 → ~02:30 Dec 27 | **CPT-main session 2** (auto re-commit, resumes from Hub) | eval of base / instruct / u50 / u70 / u90 (PPL + lm-eval) | — |
| Dec 27 ~02:30–05:30 | eval of cpt-main + sft-direct | **CPT→SFT** | — |
| ~05:30–07:00 | answers (4 models) + eval of cpt-sft | — | — |
| ~07:00–08:00 | — | — | Gemini judge (gemini-3.5-flash-lite): 240 pointwise + 120 pairwise, metrics, plots |
| ~08:00–12:00 | — | — | model cards, DATA_CARD, README, Gradio test, report draft |

Expected GPU use: A ≈ 19–20 h, B ≈ 18–19 h (both < 30 h after the reset). Slack to the 2-day deadline ≈ 12+ h.

## Grading-coverage notes (verified 2026-12-26)
- Baselines: `Qwen/Qwen2.5-0.5B` and `Qwen/Qwen2.5-0.5B-Instruct` are in every evaluation (PPL/bpb, lm-eval, answers, judge, pairwise).
- English retention is measured, not just Urdu: English PPL/bpb on FineWeb-Edu held-out text + HellaSwag, ARC-e/c, PIQA, WinoGrande (limit 1000); Urdu: test-split PPL/bpb + Belebele `urd_Arab`.
- Eval set: 60 prompts = QA 10 ur/10 en · summarization 10 ur/10 en · translation 10 ur→en/10 en→ur; QA includes reasoning, code-mixed and false-premise prompts.
- Failure analysis: `eval/failure_cases.py` tags hallucination / wrong language / repetition / accepted false premise → report §6 (Track B).
- Method to state in report + model cards: **full-parameter fine-tuning (no LoRA/QLoRA)** for both CPT and SFT; fp16 AMP with fp32 master weights, 8-bit AdamW, SDPA, Liger fused CE, gradient checkpointing.
- Known shortfall to state: SFT translation rows 4,330 vs 5,000 target (long Updesh documents removed by the 1,024-token limit); code-mixed rows are rule-based (word substitution), not human-written.

## Checklist when you wake up
1. `bash kaggle/kstatus.sh` — every finished job shows `COMPLETE`; CPT-main should be `RUNNING` (session 1 or 2).
2. HF repos exist under **bakhat125**: `urdu-scraped-voa` (with `COMPLETE` and `evidence/request_log.tsv`), `urdu-corpus-clean` (with `corpus_stats.json`), `cpt-packed` (configs u50/u70/u90/u100/main/urdu_val/en_val), `en-val-text`, `sft-bilingual` (with `sft_stats.json`), `qwen05b-sft-direct` (has `model.safetensors` + `log_history.json`, no `last-checkpoint/`), `qwen05b-cpt-u50/u70/u90`, `qwen05b-cpt-main` (`last-checkpoint/` present while training).
3. Scraped corpus ≥ 50 MB: `data/scraped_voa_urdu.jsonl` (≈ 58 MB) and `data/upload.log`.
4. Quota: `kaggle quota` (A) and the B token — both should show ~30 h total after the 05:00 reset.
5. This file's status log (below) has a line for every job start/finish/fix.

## Status log
- 2026-12-25 22:00 — code for all phases written; 60-prompt eval set written; VOA Urdu scraping started (Track A).
- 2026-12-26 00:00 — Kaggle T4x2 smoke test passed (fp16 + SDPA + Liger + 8-bit AdamW + DDP; Hub checkpoint push ~28 s; Hub resume OK). Sweep: micro 8 = 2,730 tok/s; micro 16 / no grad-ckpt / no Liger → OOM.
- 2026-12-26 00:30 — N4 v1: 26.5 k SFT rows (Urdu general and en→ur short) → builder fixed (oversampling, caps, rule-based code-mixing).
- 2026-12-26 00:50 — Plan 2 adopted. N4 v2 and N1 started on A (CPU). Scraper restarted with target 58 MB, auto-upload + COMPLETE marker; N1 waits for it.
- 2026-12-26 01:10 — khalaa verified: mounts `khalaa/hf-token-private`, authenticates as `bakhat125`, private-repo write OK.
- 2026-12-26 01:10 — **N4 v2 done**: 33,404 SFT rows (train 32,404 / val 1,000): ur-general 14,000 · en-general 10,001 · translation 4,330 (en→ur 2,237 / ur→en 2,093) · summarization 3,473 · code-mixed 1,500 (rule-based) · identity 100; dropped 8,694 > 1024 tokens, 239 eval-contaminated, 194 dup prompts. (Track B)
- 2026-12-26 01:20 — SFT masking check v1 failed: transformers 5 removed `logging_dir`, `warmup_ratio`, `group_by_length`, `safe_serialization` → replaced (`warmup_steps` ratio, `train_sampling_strategy`); all trainer args validated against transformers 5.27.1 / TRL 1.20. Masking check v2 running.
- 2026-12-26 01:35 — Judge switched to **gemini-3.5-flash-lite**; test call OK. Scraper at 27 MB. PC sleep blocked with `systemd-inhibit` (48 h).
- 2026-12-26 05:35 PKT — Scraper finished at **58.0 MB / 10,715 VOA Urdu articles**. The first upload attempt failed on DNS; the retry succeeded, and the COMPLETE marker is on `bakhat125/urdu-scraped-voa`, so N1 can continue.
  - SFT debug v2: training OK (20 steps, ~5.7–9 s/step, loss 2.05→1.91, eval_loss 1.94), and the final model was pushed at 01:30.
  - The process then hung for ~3.7 h at exit. Fix: `finish()` (barrier, destroy_process_group, os._exit) at the end of cpt.py and sft.py, plus a runner watchdog that kills torchrun 3 min after `out/FINAL_DONE`. v3 was pushed to verify the fix and print the masking check.
  - SFT budget: ~433 steps/epoch, so 2 epochs ≈ 866 steps ≈ 1.5–2 h on T4 x2.
- 2026-12-26 06:05 PKT — **SFT pipeline verified end to end** (debug v3).
  - Resume from Hub, final push and the watchdog kill all worked; the optimizer checkpoint was removed after the final push.
  - Masking was simulated locally with TRL's exact prefix logic on 300 rows: loss covers only the assistant answer plus `<|im_end|>`, with 0 prefix mismatches.
  - Known noise: 19 of 32,404 SFT answers start with a stray "steps:" (Updesh/Alpaca artifact). Left in place and noted for the DATA_CARD.
  - **SFT-direct launched on khalaa** (`khalaa/urdu-qwen-n5-sft-direct`).
  - N1 v1 failed at dedup: datasketch 2.x on Kaggle needs `scheme=` for LeanMinHash. Fixed by building LeanMinHash from the MinHash object, tested locally, and re-pushed as v2.
  - Progress bars are disabled in training (`disable_tqdm`) so logs are readable.
  - Weekly quota reset: A has 29.9 h left (reset 2027-01-02).
- 2026-12-26 06:45 PKT — **N1 done** in 51 min; pushed `bakhat125/urdu-corpus-clean` (stats saved to `results/corpus_stats.json`).
  - Size: 734,522 docs, 3,436.7 MB, 412M words, 2.01M unique words, ≈1.28B Qwen tokens.
  - wikipedia_ur: 314.6 MB (127k docs, encyclopedic).
  - voa_urdu: **56.8 MB scraped** (9,351 docs, news).
  - fineweb2_ur: 3,065 MB (598k docs, web).
  - Splits: train 719,832 / val 7,345 / test 7,345.
  - Fertility: Urdu 3.09 tok/word (2.69 bytes/tok); English 1.35 tok/word (4.59 bytes/tok).
  - All corpus requirements met: ≥500 MB, 3 sources, ≥2 genres, ≥50 MB scraped.
  - N2 (tokenize + mix) pushed on A's CPU.
- 2026-12-26 07:15 PKT — **N2 done** in about 25 min; pushed `bakhat125/cpt-packed` (stats saved to `results/cpt_mix_stats.json`).
  - Pools: 1.25B Urdu train tokens available; 153M-token English replay pool (FineWeb-Edu).
  - Ablation mixes: u50, u70, u90 and u100, about 32M tokens each, with exact shares.
  - Main mix: 160M tokens, 120M Urdu + 40M English (75/25).
  - **CPT-main launched on A** (`bakhatnasar/urdu-qwen-n3-cpt-main`, 150M tokens ≈ 1,144 steps ≈ 15.3 h, so 2 sessions). I skipped the separate CPT debug because the SFT runner path (resume, final push, watchdog) is already proven.
- 2026-12-26 07:27 PKT — **SFT-direct done on khalaa** (`bakhat125/qwen05b-sft-direct`).
  - 866 steps (2 epochs) in 1.6 h at a median 5.8 s/step.
  - eval_loss went 1.94 → 1.52 (step 200) → 1.40 → 1.33 → 1.31 (end); train loss ~1.0 in epoch 2.
  - **Ablations u50/u70/u90 pushed on khalaa** (`khalaa/urdu-qwen-n3-cpt-ablations`, 3 × 30M tokens ≈ 3 × 3.1 h, one session).
  - N6 split into **N6a_eval_pre** (base, Instruct, SFT-direct: PPL + answers + lm-eval), pushed on khalaa, and **N6b_eval_post** (u50/u70/u90, CPT-main, CPT-SFT), which runs at the end on A. Outputs are tag-suffixed (`ppl_a.jsonl`, `ppl_b.jsonl`, …) in `bakhat125/eval-results`.
  - ⚠ Account A: "Maximum batch GPU session count of 2 reached". The hung **SFT-debug v2 session (started 2026-12-25 20:25 UTC) is probably still holding a slot** until its 12 h limit (~13:25 PKT). The CLI cannot cancel it. **When you wake:** Kaggle → Your Work → urdu-qwen-n5-sft-debug → if a version is still running, *Cancel run*. CPT-main is QUEUED behind it.
  - Eval note for the report: all models get the same English bilingual system prompt at eval time, while SFT training used per-language system prompts.
- 2026-12-26 07:30 PKT — Wrote **DATA_CARD.md**: per-source table, cleaning and dedup step tables, fertility, CPT mixes, SFT buckets with licences checked against the HF cards, eval set, gaps and biases. All three GPU kernels are QUEUED (Kaggle T4 capacity).
- 2026-12-26 07:30 PKT — Wrote **README.md** (repo map, HF repos, notebook order with measured times, training-setup table: full FT, not LoRA) and a pinned **requirements.txt**. Removed the superseded local N6_eval notebook (replaced by N6a/N6b).
- 2026-12-26 07:52 PKT — **CPT-main training confirmed on real data** (live log).
  - Baseline validation loss of the base model: eval_urdu_loss **2.653**, eval_english_loss **2.698**; first train loss 2.587 at step 10.
  - Speed: **52 s/step (2,510 tok/s)**, so 1,144 steps ≈ 16.5 h. Session 1 (~11 h) should reach ~step 750 by ~18:45 PKT; session 2 (~6 h) finishes ~01:30 PKT Dec 27.
  - Khalaa: **ablations RUNNING** and **N6a_eval_pre RUNNING** (2 concurrent GPU sessions).
  - Updated plan:
    - CPT-main session 2 → CPT-SFT on khalaa (~1.6 h, ≈03:30 Dec 27) → N6b eval (~2 h, ≈05:30 Dec 27).
    - Then judge, metrics and report on the PC (Dec 27).
- 2026-12-26 08:42 PKT — **N6a done** (khalaa, ~1 h). Files are in `results/eval/` (`ppl_a.jsonl`, `answers/`).

  | Model | Urdu PPL | Urdu bpb | English PPL | English bpb |
  |---|---|---|---|---|
  | Qwen2.5-0.5B (base) | 12.144 | 1.3346 | 13.157 | 0.7931 |
  | Qwen2.5-0.5B-Instruct | 12.915 | 1.3675 | 13.837 | 0.8086 |
  | SFT-direct | **7.226** | **1.0571** | 15.149 | 0.8365 |

  - SFT-direct improves Urdu (it saw lots of Urdu text) but forgets some English (+15% PPL).
  - Answers: 60/60 per model, none empty.
  - lm-eval **OOM** (batch 32 × fp32 × 151k vocab ≈ 20 GB). Fixed: batch 4, and lm-eval is now split across both GPUs. **N6c_lmeval_pre** pushed on khalaa to redo lm-eval for base, Instruct and SFT-direct.
  - Gemini pointwise judge started locally on the 3 available answer sets.
  - Failure-case candidates already visible:
    - base: Urdu degenerates into repetition ("Pakistani ڈالی ہے۔" loop) and answers en→ur in Chinese.
    - Instruct: echoes the Urdu question.
    - SFT-direct: fluent but hallucinated Urdu (photosynthesis → "Futuroscope film project").
- 2026-12-26 08:56 PKT — **Gemini pointwise judge** (gemini-3.5-flash-lite, 0–10 scale, 60 prompts each) done for 3 models; mean correctness / helpfulness / fluency / language consistency: base 2.90/2.77/3.52/4.90, Instruct 3.65/3.57/5.43/6.37, SFT-direct 3.73/3.62/5.70/**8.53**. Files: `results/judge/point_*.jsonl`. Pairwise runs wait for CPT-SFT.
- 2026-12-26 09:41 PKT — **N6c lm-eval done** (batch 4, ~1 h). Scores are acc_norm where available, otherwise acc, ≤1000 items per task; file `results/eval/lm_eval_summary_c.json`.

  | Model | HellaSwag | ARC-e | ARC-c | PIQA | WinoGrande | Belebele-urd |
  |---|---|---|---|---|---|---|
  | base | 49.4 | 59.4 | 32.2 | 70.6 | 57.3 | 23.67 |
  | Instruct | 51.0 | 59.7 | 33.6 | 70.6 | 56.6 | 28.56 |
  | SFT-direct | 50.1 | 58.7 | 33.2 | 70.9 | 56.9 | **35.0** |

  English reasoning is unchanged (±1 point), while Urdu reading comprehension improves by +11.3 points over base.
- 2026-12-26 09:42 PKT — metrics.py adapted (reads judge `point_*` files; `--ppl`/`--lmeval` accept globs over the per-phase files) and tested: `results/tables.md` and `results/all_results.json` generated for 3 models. Interim: chrF++ en→ur base 3.3 / Instruct 8.2 / SFT-direct 15.8; ur→en 2.2 / 21.6 / 25.7; language consistency 0.73 / 0.80 / 0.92.
- 2026-12-26 17:22 PKT — **Q1 ablations finished** on khalaa (229 steps × 131k tokens = 30M each, ~3.2 h each).

  | Mix | Urdu val loss | English val loss |
  |---|---|---|
  | base (step 0) | 2.653 | 2.698 |
  | u50 | 1.734 | 2.706 |
  | u70 | 1.690 | 2.715 |
  | u90 | 1.650 | 2.744 |

  - Monotonic trade-off: more Urdu → better Urdu, more English forgetting. Even u90 forgets only +0.046 nats of English.
  - CPT-main at step 600: Urdu 1.478, English 2.753.
  - **N6d_eval_abl** (PPL + lm-eval for u50/u70/u90) pushed on khalaa; N6b now covers only CPT-main and CPT-SFT.
  - Auto-resubmit watcher is armed for CPT-main session 2.
- 2026-12-26 18:41 PKT — **CPT-main session 1 ended at step 752**: StopAfterHours saved the checkpoint and pushed it to the Hub at 18:35. Auto-resubmitted as v2 at 18:40; it resumes from step 752, with 392 steps left ≈ 5.7 h, ETA ≈ 00:45 Dec 27.
  - `kaggle/chain_final.sh` is running (log in `data/chain_final.log`): CPT-main final → push CPT-SFT on khalaa → CPT-SFT final → push N6b eval on khalaa.
  - Each step checks that the previous model is final on the Hub before starting.
- 2026-12-26 21:20 PKT — **N6d done: Q1 ablation eval** (`results/eval/ppl_d.jsonl`, `lm_eval_summary_d.json`).

  | Model | Urdu PPL | Urdu bpb | English PPL | English bpb | HellaSwag | ARC-e | ARC-c | PIQA | Wino | Belebele-urd |
  |---|---|---|---|---|---|---|---|---|---|---|
  | base | 12.144 | 1.335 | 13.157 | 0.793 | 49.4 | 59.4 | 32.2 | 70.6 | 57.3 | 23.67 |
  | u50 | 5.007 | 0.861 | 13.550 | 0.802 | 50.5 | 62.4 | 31.6 | 70.1 | 57.3 | 25.78 |
  | u70 | 4.790 | 0.837 | 13.661 | 0.805 | 48.0 | 60.5 | 31.8 | 69.6 | 57.4 | 25.00 |
  | u90 | 4.613 | 0.817 | 14.009 | 0.812 | 47.4 | 60.1 | 31.5 | 68.8 | 57.5 | 24.00 |

  - Urdu PPL improves 2.4–2.6× with any mix. More Urdu helps Urdu a little (5.01 → 4.61) and costs English (+3% → +6.5% PPL; HellaSwag −3 points at u90).
  - Belebele barely moves for CPT-only models (24–26): the gain comes from SFT.
  - Quota left: A 18.8 h, khalaa 16.6 h. CPT-main v2 is still QUEUED (Kaggle capacity) since 18:40; quota is fine and sft-debug is COMPLETE.

- **2026-12-27 01:05 PKT**: CPT-main v2 left the queue at 21:50 and is RUNNING. Checkpoint at step 900/1145: Urdu validation loss 1.428, English 2.735. ETA about 03:45; then chain_final.sh runs CPT-SFT and N6b on khalaa.

- **2026-12-27 08:25 PKT**: CHAIN DONE.
  - CPT-main finished at 04:07: 1145 steps, final Urdu validation loss 1.412, English 2.727. CPT-SFT finished at 06:47; N6b finished at 08:23. Both repos are final on the Hub (model.safetensors present, no last-checkpoint).
  - PPL: cpt-main Urdu 3.642 (bpb 0.691), English 13.886; cpt-sft Urdu 4.050, English 15.695.
  - lm-eval: cpt-main HellaSwag 48.1, ARC-e 62.9, ARC-c 32.2, PIQA 70.1, WinoGrande 56.5, Belebele-urd 28.56. cpt-sft 49.7 / 60.3 / 32.8 / 69.6 / 55.8 / 32.56.
  - Figures are in report/figures/ (scripts/make_plots.py). The Gemini judge is running for cpt-sft (pointwise, plus pairwise vs sft-direct and vs Instruct).

- **2026-12-27 ~09:10 PKT**: ALL PIPELINE WORK DONE.
  - Judge (gemini-3.5-flash-lite):
    - cpt-sft pointwise mean 6.46 (Urdu 5.66 / English 7.27). For comparison: sft-direct 5.40, Instruct 4.75, base 3.52.
    - chrF++ en→ur 29.2, ur→en 50.0; language consistency 0.97.
    - Pairwise vs sft-direct: 16 wins / 33 ties / 11 losses (Wilcoxon on pointwise scores p=3e-4). Vs Instruct: 24 / 22 / 14 (Urdu 15–2).
  - Written: results/tables.md, all_results.json, failure_cases.md; report/figures (4 plots); report/report.md and report.pdf (6 pages).
  - Model cards uploaded to all 6 model repos; all repos are still private.
  - Gradio demo fixed for Gradio 6 and tested on CPU.
  - Human-check sheet written to results/human_check/.

### Remaining (needs the team)
1. Track A and Track B members each blind-score `results/human_check/sheet.csv` (columns rater1 and rater2, 1–10). Then run `python scripts/make_human_check.py --score` and add the correlation to report §7.
2. Decide whether to delete the debug repos/kernels (qwen05b-sft-debug, qwen05b-cpt-debug, smoke-test kernels).
3. Push the repo to GitHub, and make qwen05b-cpt-main and qwen05b-cpt-sft public when the instructor allows.
4. Rehearse the demo prompts (demo/app.py examples).

- **2026-12-27**: debug artifacts deleted with user approval (HF `qwen05b-sft-debug`, Kaggle `urdu-qwen-n5-sft-debug`). Code pushed to GitHub as `bakhat123/urdu-qwen-bilingual` (branch main). The scraped article text is excluded by .gitignore.
- **2026-12-27**: GitHub repo recreated by the user (to clear a cached contributor list); clean history re-pushed.
