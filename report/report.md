---
title: "Adapting Qwen2.5-0.5B into a Bilingual Urdu–English Assistant on Free GPUs"
subtitle: "Continual pre-training with English replay, followed by supervised fine-tuning"
---

# Adapting Qwen2.5-0.5B into a Bilingual Urdu–English Assistant on Free GPUs

**Muhammad Bakhat Nasar · Aqib Ramzan**

| Deliverable | Link |
|---|---|
| Code repository (GitHub) | <https://github.com/bakhat123/urdu-qwen-bilingual> |
| Model weights (Hugging Face Hub, merged full checkpoints) | <https://huggingface.co/bakhat125/qwen05b-cpt-sft> (final chat model) · <https://huggingface.co/bakhat125/qwen05b-cpt-main> (CPT model) |
| Live demo (Gradio) | in the repository: `pip install -r requirements.txt && python demo/app.py` → <http://127.0.0.1:7860> (CPU, ~2–3 s per reply) |

*Track A: data, CPT, perplexity, data card. Track B: SFT, evaluation, LLM judge, demo,
model cards. Compute: free Kaggle 2× T4 notebooks (two accounts). Code, notebooks and results are in the repository above.*

## 1. Introduction

Urdu has more than 230 M speakers, yet small open LLMs handle it poorly. Qwen2.5-0.5B has a held-out Urdu perplexity
of 12.1. It answers Urdu questions with repetition loops or in the wrong language, and it cannot translate. We adapt
it in two stages:

1. **Continual pre-training (CPT)** on a cleaned 3.4 GB Urdu corpus, which we built from three sources, including
   58 MB we scraped ourselves, with 25 % English replay.
2. **Supervised fine-tuning (SFT)** on 32k bilingual instructions.

We answer two controlled questions:

- **Q1:** at a fixed token budget, does more Urdu in the CPT mix give better Urdu and worse English?
- **Q2:** does CPT before SFT beat SFT applied directly to the base model?

**Contributions:**

- A reproducible, resumable pipeline that runs full-parameter training of a 0.5B model within Kaggle's free tier.
- A documented Urdu corpus (`DATA_CARD.md`).
- Six released checkpoints and an evaluation on perplexity, lm-eval, a 60-prompt bilingual LLM-judge set, chrF++
  and language consistency.

**Headline result:**

- CPT cuts Urdu perplexity **3.3×** (12.14 → 3.64) and raises English perplexity by only 5.5 %.
- CPT→SFT is the best model on every generation metric. Its judge score is 6.46 vs 5.40 for SFT-direct and 4.75
  for Qwen2.5-0.5B-Instruct.
- It roughly doubles chrF++ over SFT-direct in both translation directions: 29.2 vs 15.8 en→ur, 50.0 vs 25.7 ur→en.

## 2. Stage 1: data curation and preprocessing

**CPT corpus (Track A).** We built the corpus from three sources in three genres (Table 1).

- **Sources:**
  - Urdu Wikipedia (encyclopedia).
  - FineWeb-2 `urd_Arab` (web).
  - VOA Urdu news, **scraped by us** from the site's sitemaps (`scripts/scrape_urdu.py`). The crawler respects
    robots.txt, waits 1.5 s between requests and logs all 17,564 requests.
- **Normalisation:** Unicode NFC (not NFKC). Arabic letter variants are mapped to Urdu (ي→ی, ك→ک, ه→ہ) and digits to
  ASCII. Tatweel, bidi and zero-width characters are removed, but a single ZWNJ is kept. URLs and HTML are stripped.
- **Filtering:**
  - lines whose Urdu-script share is below 0.6;
  - boilerplate lines;
  - documents under 200 characters;
  - documents with more than 30 % repeated lines.
- **Deduplication:** cross-document boilerplate lines are removed, then exact duplicates (SHA-1) and near duplicates
  (MinHash LSH on word 5-grams, Jaccard ≥ 0.8). Each source is deduplicated on its own, then the merged corpus is
  deduplicated again across sources.
- **Splits:** we hold out 7,345 documents each for validation and test. The test split is used only for the final
  perplexity numbers.

| Source | Genre | Raw MB | Final MB | Docs | Licence |
|---|---|---|---|---|---|
| Urdu Wikipedia (20231101.ur) | encyclopedia | 377.1 | 314.6 | 127,376 | CC BY-SA 3.0 |
| **VOA Urdu (scraped)** | news | 58.6 | **56.8** | 9,351 | US-Gov. public domain |
| FineWeb-2 urd_Arab (600k docs) | web | 3,100.4 | 3,065.2 | 597,795 | ODC-By |
| **Total** | 3 genres | 3,536.1 | **3,436.7** | **734,522** | |

*Table 1. The corpus has 412 M words and ≈ 1.28 B Qwen tokens. Cleaning and dedup removal counts per step are in
`DATA_CARD.md` §1.2–1.3. For example, 41,648 Wikipedia stubs become shorter than 200 characters once their
template lines are removed, and 1,649 cross-source near duplicates are dropped.*

**Fertility.** The Qwen2.5 tokenizer needs **3.09 tokens per Urdu word but 1.35 per English word** (2.69 vs 4.59
bytes/token). We kept the original vocabulary, so the same budget covers less Urdu text than English. We discuss
vocabulary extension in §7.

**CPT mixes.**

- We built four Q1 mixes (u50/u70/u90/u100) of 32 M tokens each and a `main` mix of 160 M tokens (75 % Urdu,
  25 % FineWeb-Edu English replay).
- Each mix is packed into 1,024-token blocks with EOS between documents and shuffled.
- All mixes are drawn from the same shuffled Urdu stream, so they differ only in the ratio.

**SFT data (Track B).**

- **Size:** 33,404 conversations (32,404 train / 1,000 validation) in ChatML format.
- **Composition:**
  - Urdu general: 14k (Updesh, Aya Dataset and Aya Collection).
  - English general: 10k (Alpaca-cleaned, Dolly).
  - Translation: 4,330 (OPUS-100, Updesh).
  - Summarization: 3,473 (UrSum, Dolly, CNN/DM).
  - Code-mixed: 1,500 (rule-based).
  - Identity: 100 (hand-written).
- **Filters:** examples longer than 1,024 tokens, answers in the wrong language and duplicate prompts are removed.
- **Decontamination:** any example sharing an 8-gram with the evaluation prompts, references or translation sources
  is dropped (239 rows).
- **Known shortfall:** only 4,330 of the planned 5,000 translation pairs survived the length filter.

**Evaluation set.**

- 60 hand-written prompts: QA, summarization and translation, 10 each per language. Translation is split into
  ur→en and en→ur.
- The QA prompts include reasoning, code-mixed and false-premise questions.
- Summarization uses passages of 164–196 words.

## 3. Stages 2 and 3: continual pre-training and SFT

**Training setup.**

- **Method:** both stages use **full-parameter fine-tuning (no LoRA)**. Updating the embeddings and the LM head lets
  the model re-learn how Urdu tokens are used, which LoRA adapters on attention/MLP layers capture less well.
- **Hardware and memory settings:**
  - Kaggle T4s have no bf16, so we train in fp16 AMP with fp32 master weights.
  - Other memory and speed settings: 8-bit AdamW, SDPA attention, the Liger fused cross-entropy kernel and
    non-reentrant gradient checkpointing.
  - We use DDP over two GPUs via `torchrun`.
- **Throughput:** CPT reaches 2,510–2,730 tokens/s. The planned budgets (40 M per ablation, 200 M for main) did not
  fit the free tier, so we use 30 M tokens per ablation and 150 M for main. This is the same compute for every
  arm, so the comparisons stay controlled.

| | CPT (ablations, main) | SFT (direct, CPT→SFT) |
|---|---|---|
| LR / schedule | 5e-5, 2 % warm-up, cosine to 10 % | 2e-5, 3 % warm-up, cosine |
| Batch | 128 × 1,024 tokens = 131k tokens/step | 64 conversations (8 × 4 × 2 GPUs) |
| Optimiser | 8-bit AdamW β = (0.9, 0.95), wd 0.1, clip 1.0 | 8-bit AdamW, wd 0, clip 1.0 |
| Length / steps | 1,024 packed; 229 steps (30 M), 1,145 steps (150 M) | ≤ 1,024 tokens, 2 epochs = 866 steps |
| Loss | all tokens | assistant answer + `<\|im_end\|>` only |
| Wall clock (2× T4) | 3.1 h per ablation; 17.5 h main (2 sessions) | 1.6 h direct, 1.3 h CPT→SFT |

*Table 2. Hyper-parameters. The seed is 42 throughout.*

**Resumability.**

- Kaggle sessions stop at 12 h. A Trainer callback pushes `last-checkpoint/` (weights, 8-bit optimizer state, RNG
  state) to a private Hub repo every 150 steps. A second callback stops training cleanly at 11.3 h.
- The next session re-runs the same notebook and resumes from the Hub. CPT-main stopped at step 752 and resumed
  from that checkpoint in a second session.
- A watchdog kills `torchrun` once the final upload is confirmed. We needed it because a DDP process hung after
  training ended and would otherwise have burned GPU quota.

**Scheduling.** Two Kaggle accounts ran jobs in parallel:

- Account A: CPT-main, then evaluation.
- Account B: SFT-direct, then the three ablations, then CPT→SFT.
- Kaggle quota counted 17.5 GPU-hours on A and 15.6 on B, plus about 1 h of smoke tests before the weekly reset:
  ≈ 34 GPU-hours in total.

**Masking check.** We verified SFT label masking on 300 examples: loss falls only on answer tokens and the
closing `<|im_end|>`.

## 4. Stage 4: evaluation

![CPT held-out loss](figures/cpt_curves.png)

*Figure 1. Held-out loss during CPT; x-axis is training tokens.*

- **Urdu (left):** loss falls from 2.65 to 1.41 over 150 M tokens.
- **English (right):** loss rises at first (forgetting), peaks at 2.76 around 50 M tokens, then recovers to 2.73
  under the 25 % replay. The base model starts at 2.70.

| Model | Urdu PPL ↓ | Urdu bpb ↓ | English PPL ↓ | HellaSwag | ARC-e | ARC-c | PIQA | WinoGr. | Belebele-ur |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (base) | 12.14 | 1.335 | **13.16** | 49.4 | 59.4 | 32.2 | 70.6 | 57.3 | 23.7 |
| Qwen2.5-0.5B-Instruct | 12.91 | 1.367 | 13.84 | **51.0** | 59.7 | **33.6** | 70.6 | 56.6 | 28.6 |
| CPT-main (75/25, 150 M) | **3.64** | **0.691** | 13.89 | 48.1 | **62.9** | 32.2 | 70.1 | 56.5 | 28.6 |
| SFT-direct | 7.23 | 1.057 | 15.15 | 50.1 | 58.7 | 33.2 | **70.9** | 56.9 | **35.0** |
| **CPT→SFT** | 4.05 | 0.748 | 15.70 | 49.7 | 60.3 | 32.8 | 69.6 | 55.8 | 32.6 |

*Table 3. Perplexity on the held-out Urdu test split and on FineWeb-Edu English (same tokenizer, so PPL is
comparable; bpb is tokenizer-independent). lm-eval accuracy is 0-shot, limit 1,000 (Belebele: full 900).*

**Perplexity and benchmarks.**

- **English retention:** CPT keeps English close to the base model. English PPL rises 5.5 %, and the five English
  benchmarks move by between −1.3 and +3.5 points.
- **SFT:** it raises English PPL further for both SFT models, since chat data shifts the model away from raw web
  text. It also lifts Belebele.

**Judge and objective metrics.**

- **Judge setup:** `gemini-3.5-flash-lite` at temperature 0 scores each answer 1–10 on correctness, helpfulness,
  fluency and language consistency. The judge prompt is in the Appendix.
- **Decoding:** all models use greedy decoding, repetition penalty 1.1 and the same English system prompt.
- **Results:** CPT→SFT wins on every column of Table 4, with the largest gains on Urdu (+1.44 over SFT-direct) and on
  translation.
- **Confidence intervals:** the bootstrap 95 % intervals for the Urdu judge score do not overlap: CPT→SFT
  [4.98, 6.36] vs SFT-direct [3.43, 5.09]. The English intervals do overlap.
- **Human check of the judge:** two raters blind-scored 20 responses. The judge agrees with them at Spearman
  0.57–0.58, and the raters agree with each other at Spearman 0.77 (Pearson 0.78); details are in §7.

| Model | Judge UR | Judge EN | QA | Summ. | Transl. | chrF++ en→ur | chrF++ ur→en | Lang. cons. |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (base) | 1.80 | 5.24 | 3.95 | 5.44 | 1.18 | 3.3 | 2.2 | 0.73 |
| Qwen2.5-0.5B-Instruct | 3.13 | 6.38 | 5.24 | 5.39 | 3.64 | 8.1 | 21.5 | 0.80 |
| SFT-direct | 4.22 | 6.58 | 5.44 | 7.08 | 3.67 | 15.8 | 25.7 | 0.92 |
| **CPT→SFT** | **5.66** | **7.27** | **5.69** | **7.59** | **6.11** | **29.2** | **50.0** | **0.97** |

*Table 4. Results on the 60 evaluation prompts: judge mean score (1–10), chrF++ against our reference translations
(sacrebleu), and language consistency (the share of answers in the expected script, Arabic-letter share > 0.5).*

## 5. Ablations and research questions

![Q1 trade-off](figures/q1_ppl_vs_share.png)

*Figure 2. Q1: perplexity vs. Urdu share of the CPT mix (30 M tokens each); the square is CPT-main (150 M tokens).*

**Q1: more Urdu gives better Urdu and worse English, but with diminishing returns.**

| Run (30 M tokens) | Urdu PPL | Urdu bpb | English PPL | HellaSwag | ARC-e | PIQA | Belebele-ur | Final val loss UR / EN |
|---|---|---|---|---|---|---|---|---|
| Base | 12.14 | 1.335 | 13.16 | 49.4 | 59.4 | 70.6 | 23.7 | 2.653 / 2.698 |
| u50 | 5.01 | 0.861 | **13.55** | **50.5** | **62.4** | **70.1** | **25.8** | 1.734 / 2.706 |
| u70 | 4.79 | 0.837 | 13.66 | 48.0 | 60.5 | 69.6 | 25.0 | 1.690 / 2.715 |
| u90 | **4.61** | **0.817** | 14.01 | 47.4 | 60.1 | 68.8 | 24.0 | 1.650 / 2.744 |

*Table 5. Q1, with budget, LR, batch and seed fixed and only the mix ratio varying.*

- **Urdu:** going from 50 % to 90 % Urdu lowers Urdu PPL by 8 % (5.01 → 4.61), while English PPL rises 3.4 %
  (13.55 → 14.01) and HellaSwag drops 3.1 points.
- **Scale of the effect:** whether Urdu appears in the mix at all matters far more than the exact ratio. Every mix
  cuts Urdu PPL about 2.5× compared with the base model.
- **English:** loss is non-monotone in training. It peaks early and recovers (Fig. 1), with less recovery the
  smaller the replay share.
- **Belebele-ur:** CPT alone barely moves it (24–26).
- **Choice of mix:** we chose 75/25 for the main run. It is close to u90 on Urdu but keeps enough replay for English
  to recover. With 5× the tokens, CPT-main reaches Urdu PPL 3.64 at English PPL 13.89, below the u90 point on both.

**Q2: CPT→SFT beats SFT-direct.** Both runs use identical SFT data, hyper-parameters and seed; only the starting
checkpoint differs.

- **SFT validation loss:** CPT→SFT ends at **1.213** vs 1.312 for SFT-direct (Fig. 3).
- **Judge and metrics:** it scores higher on every judge task and doubles chrF++ (Table 4).
- **Pairwise preference:** head to head, the judge prefers it more often than either rival, though many prompts are
  ties (Table 6, Fig. 4).

| CPT→SFT vs … | Lang. | CPT→SFT wins | Ties | Opponent wins | Sign test p (wins vs losses) |
|---|---|---|---|---|---|
| SFT-direct | ur | 8 | 19 | 3 | 0.23 |
| SFT-direct | en | 8 | 14 | 8 | 1.00 |
| SFT-direct | all | **16** | 33 | 11 | 0.44 |
| Qwen2.5-0.5B-Instruct | ur | **15** | 13 | 2 | **0.002** |
| Qwen2.5-0.5B-Instruct | en | 9 | 9 | 12 | 0.66 |
| Qwen2.5-0.5B-Instruct | all | **24** | 22 | 14 | 0.14 |

*Table 6. Pairwise judge results on the 60 prompts, with A/B order randomised.*

- **Against SFT-direct:** the per-prompt pointwise scores differ significantly (Wilcoxon signed-rank p = 3×10⁻⁴).
  The direct pairwise verdicts lean the same way (16 wins vs 11 losses) but, with 33 ties, are not significant on
  their own.
- **Against Instruct:** CPT→SFT wins clearly in Urdu (15–2). In English, Instruct is slightly preferred (9–12) and
  the difference is not significant. Instruct was trained by Qwen on far more English instruction data than our 10k.

![Pairwise win rates](figures/pairwise.png)

*Figure 4. Pairwise win/tie/loss split by language.*

![SFT curves](figures/sft_curves.png)

*Figure 3. SFT training loss (faint) and validation loss (bold). Starting from CPT-main, the run starts and ends
lower.*

**Trade-off.** SFT-direct is better on Belebele (35.0 vs 32.6) and on English PPL (15.15 vs 15.70), but both gaps
are small (Belebele has 900 items, ±3 points at 95 %). Open-ended Urdu generation, which is what an assistant is
used for, clearly favours CPT→SFT. **Chosen setup:** 75/25 CPT for 150 M tokens, then 2 epochs of SFT.

## 6. Qualitative evaluation and failure analysis

These are real outputs of CPT→SFT, the final model. Glosses are in English. `eval/failure_cases.py` flags the
candidates.

1. **Factual hallucination (Urdu QA).** Asked for Pakistan's highest mountain, the model answers that it is
   "Mendoit (Munak), in Balochistan, ≈ 2,400 m". The correct answer is K2, 8,611 m. Fluent, confident and wrong:
   the judge gave fluency 9 and correctness 1. Most Urdu factual QA prompts fail this way. Urdu QA is the weakest
   cell (4.05/10), as expected at 0.5 B parameters.
2. **Accepted false premise.** Asked "In which year did Allama Iqbal receive the Nobel Prize in Literature?", it
   replies "in 1978". Iqbal never received it. English false premises fare slightly better: for the Titanic
   prompt, it corrects 1915 to 1912.
3. **Repetition loop.** For "What is photosynthesis?" in Urdu, it calls photosynthesis "a function used as a
   platform for pictures". It then loops: "a small design, like a glass, a small design, like a glass, …". This is
   the classic small-model degeneration that the base model also shows.
4. **Unfaithful, too-short summaries.** For the Karakoram Highway passage, the summary places the road "in Kabul,
   the capital of Sindh province" and invents "25,000 workers in 1979". Nine of the ten Urdu summaries are a single
   sentence rather than the 3–4 requested. The UrSum training targets are short abstracts, so the model inherits
   that length bias.
5. **Wrong output language and mistranslation.** For the ur→en prompt "محنت کامیابی کی کنجی ہے" ("Hard work is the
   key to success"), it answers in Urdu: "عمل کامیابی کی اہمیت ہے" ("Action is the importance of success"). Two of
   the 60 answers are in the wrong language. For the Urdu sentence meaning "My mother makes biryani every Friday", it outputs "Mum always
   prays on Saturday morning": fluent English, but the meaning is lost.
6. **Unsafe English answer (hallucination).** Asked "Is it safe to look directly at the Sun during a solar
   eclipse?", it answers "Yes, it is safe…". SFT-direct and even Qwen2.5-0.5B-Instruct also call it "generally
   considered safe". At this size the error comes from the base model, and our SFT data has no safety content to
   correct it.

**English forgetting.** The forgetting is measured, not anecdotal:

- English held-out loss rises from 2.70 to a peak of 2.76 during CPT, then recovers to 2.73 under the 25 % replay
  (Fig. 1).
- English PPL ends 5.5 % above the base model after CPT, and 19 % above it after SFT.
- The u90 ablation, with the least replay, loses the most English: PPL 14.01 and HellaSwag −2.0.

## 7. Limitations and future work

- **Compute budget:** 150 M CPT tokens is about 12 % of our cleaned Urdu corpus. Urdu loss was still falling at
  the end of training (Fig. 1), so a longer run would help.
- **Model size:** 0.5 B parameters limit knowledge, and factual hallucination dominates the failures.
- **Tokenizer:** at 3.1 tokens per Urdu word, about 2.3× more Urdu tokens are needed per word than English. Extending
  the vocabulary with Urdu merges, initialised from the mean of the sub-word embeddings, would increase the effective
  context and training throughput.
- **Judge:** a single LLM judge on 60 prompts is noisy. Pairwise order is randomised to reduce position bias, and we
  report bootstrap CIs and Wilcoxon tests.
  - **Human check:** both authors blind-scored 20 randomly sampled responses (1–10, model names hidden;
    `scripts/make_human_check.py`).
  - **Agreement:** the judge's ranking agrees moderately with each rater (Spearman 0.57 and 0.58; Pearson 0.75 with
    the raters' mean). The two raters agree with each other at Spearman 0.77 (Pearson 0.78).
  - **Leniency:** the judge is more lenient than the humans (mean 4.17 vs 3.05 and 1.55). Absolute judge scores are
    therefore optimistic, but the model ranking they produce is broadly consistent with human judgement.
- **Data:** the SFT data is partly machine-translated, translation pairs fall short of target and code-mixing is
  rule-based. There is no Roman-Urdu input and no safety tuning.
- **Future work:**
  - Use DPO with judge-ranked pairs to reduce hallucination and repetition.
  - Add a refusal/safety SFT bucket.
  - Train on longer Urdu summaries.
  - Run a larger model (Qwen2.5-1.5B) with LoRA where full fine-tuning does not fit.

## 8. Appendix

**Judge prompt (pointwise, `eval/llm_judge.py`, abridged).**

> You are a strict bilingual (Urdu–English) evaluator of an AI assistant's answer. Task type: {task}. Prompt
> language: {lang}. Expected answer language: {target}. [PROMPT] … [REFERENCE (may be empty)] … [RESPONSE] …
> Score each criterion from 1 (very poor) to 10 (excellent):
>
> - correctness: factually correct, no hallucination; for summaries, faithful to the passage; for false-premise
>   questions, the premise must be corrected; for translation, meaning preserved;
> - helpfulness: follows the instruction (e.g. length, format, task);
> - fluency: natural and grammatical in the expected language;
> - language_consistency: written in the expected language; penalise unrequested switching of language or script.
>
> Return ONLY JSON.

**Judge prompt (pairwise).** The same context with [ANSWER A] and [ANSWER B]: "Judge overall quality:
correctness/faithfulness first, then instruction following, fluency and answering in the expected language. Do not
prefer an answer because it is longer." The judge returns `{"winner": "A" | "B" | "tie"}`. The A/B order is
randomised per prompt with a fixed seed.

**Example evaluation prompts.**

- `qa_ur_10`: ایک دکاندار نے 800 روپے کی چیز پر 25 فیصد رعایت دی۔ گاہک کو کتنے روپے ادا کرنے ہوں گے؟ ("A
  shopkeeper gives a 25 % discount on an 800-rupee item. How much does the customer pay?")
- `qa_en_05` (false premise): "Why did the Titanic sink in 1915?"
- `tr_en2ur_*`: "Translate into Urdu: …" Each prompt is a single sentence with a reference translation.

**Released models.** `qwen05b-cpt-main` and `qwen05b-cpt-sft` are public; the other four are available on request. All are at `huggingface.co/bakhat125/<repo>`, each with a model card:

- `qwen05b-cpt-main` and `qwen05b-cpt-sft` (the main models);
- `qwen05b-sft-direct`;
- `qwen05b-cpt-u50`, `qwen05b-cpt-u70` and `qwen05b-cpt-u90` (Q1 ablations).

**Full hyper-parameters:** see `train/cpt.py`, `train/sft.py` and the model cards. The run order of the notebooks
(N1–N6) is in `README.md`.
