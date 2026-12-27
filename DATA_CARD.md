# DATA_CARD — Urdu–English Qwen2.5-0.5B project

All numbers come from the pipeline logs: `results/corpus_stats.json` (N1), `results/cpt_mix_stats.json` (N2) and
`sft_stats.json` in `bakhat125/sft-bilingual` (N4). "MB" means MB of UTF-8 text (10^6 bytes). Urdu letters take
2 bytes in UTF-8, so 1 MB of Urdu holds about 0.45 M characters. Every dataset repository listed here is **private**.

## 1. Urdu pre-training corpus — `bakhat125/urdu-corpus-clean`

| Source | URL / HF id | Genre | Licence | Collected | Raw MB | Clean MB | Final MB | Docs (final) |
|---|---|---|---|---|---|---|---|---|
| Urdu Wikipedia | `wikimedia/wikipedia`, config `20231101.ur` | encyclopedia | CC BY-SA 3.0 / GFDL | 2026-12-26 (N1) | 377.1 | 357.8 | 314.6 | 127,376 |
| **VOA Urdu (scraped by us)** | https://www.urduvoa.com (sitemaps) | news | US-Government work, public domain | 2026-12-25 22:06 → 2026-12-26 05:10 PKT | 58.6 | 57.8 | **56.8** | 9,351 |
| FineWeb-2 Urdu | `HuggingFaceFW/fineweb-2`, config `urd_Arab` (first 600k docs, streamed) | web | ODC-By 1.0 | 2026-12-26 (N1) | 3,100.4 | 3,084.4 | 3,065.2 | 597,795 |
| **Total** | | 3 sources, 3 genres | | | 3,536.1 | 3,500.0 | **3,436.7** | **734,522** |

- **Totals:** 734,522 docs; 3,436.7 MB; 412.4 M words; 2,011,732 unique Urdu words. That is ≈1.28 B Qwen tokens, estimated from bytes/token on the validation set.
- **Splits** (random, seed 42; validation and test = max(1000, 1%) of docs each):

  | Split | Docs |
  |---|---|
  | train | 719,832 |
  | validation | 7,345 |
  | test | 7,345 |

- **Test split usage:** the test split is used only for the final perplexity / bits-per-byte numbers, and no CPT mix draws from it.
- **Scraped text:** it is not redistributed. The HF copy (`bakhat125/urdu-scraped-voa`) is private and exists only so the Kaggle notebooks can read it.

### 1.1 How the scraped data was collected (`scripts/scrape_urdu.py`)

- **Discovery:** article URLs come from the site's sitemap index. Video, section and hreflang sitemaps are skipped.
- **Politeness:**
  - Each URL is checked against `robots.txt` (`urllib.robotparser`).
  - There is a 1.5 s delay between requests, with a single connection.
  - The User-Agent identifies the crawler: `UrduCorpusStudentProject/1.0 (academic, non-commercial research crawler)`.
  - Network errors get exponential back-off (30 s, 60 s, …).
- **Request log:** every request is logged to `data/scraped_voa_urdu_log.tsv` (17,564 entries).
  - 10,635 entries returned HTTP 200.
  - 6,929 were `ERR`. These were DNS/timeout failures on our home connection during the first hour, before the back-off fix; failed URLs were retried on restart.
  - There were no robots.txt disallows.
- **Extraction:** article body only (`trafilatura.extract`, comments and tables excluded). Navigation, bylines, share widgets and "related" boxes are dropped. The `url` field is kept for provenance.
- **Time span:** mostly 2023–2025 articles (by URL date). Topics are international and Pakistani news, politics, health and culture.

### 1.2 Cleaning steps (`scripts/normalize.py`, `scripts/clean_filter.py`)

**Normalisation**, applied to every source:
- Unicode NFC.
- Arabic → Urdu letter variants: ي/ى→ی, ك→ک, ه/ە→ہ.
- Arabic-Indic digits → ASCII.
- Remove tatweel, ZWSP/ZWJ, bidi marks, BOM and soft hyphens; collapse ZWNJ runs (single ZWNJ kept, since it matters in Urdu orthography).
- Strip HTML and URLs; normalise whitespace.

**Filtering:**

| Step | Rule | Wikipedia | VOA | FineWeb-2 |
|---|---|---|---|---|
| Input docs | — | 200,154 | 10,715 | 600,000 |
| Non-Urdu **lines** removed | Urdu-script share of letters < 0.6 | 187,475 lines | 10,236 lines | 248,932 lines |
| Boilerplate lines (in-doc) | short lines with phrases such as مزید پڑھیں ("read more"), شیئر کریں ("share"), جملہ حقوق محفوظ ("all rights reserved") | 351 | — | 14,589 |
| Docs too short | < 200 chars after line filtering | 30,596 | 0 | 128 |
| Docs repetitive | > 30% duplicated lines | 115 | 4 | 26 |
| **Docs after cleaning** | | 169,443 (357.8 MB) | 10,711 (57.8 MB) | 599,846 (3,084.4 MB) |

### 1.3 Deduplication (`scripts/dedup.py`)

The pass runs per source first, then once across all sources in the order Wikipedia → VOA → FineWeb-2 (earlier sources win ties). It has three parts:
- **Cross-document boilerplate lines:** a line under 100 chars that appears in more than 50 docs is removed everywhere.
- **Exact duplicates:** SHA-1 of the whitespace-normalised text.
- **Near duplicates:** MinHash LSH on word 5-grams, 64 permutations, Jaccard ≥ 0.8.

| Step | Wikipedia | VOA | FineWeb-2 | Cross-source |
|---|---|---|---|---|
| Boilerplate line types | 2,889 | 24 | 702 | 71 |
| Docs < 200 chars after boilerplate removal | 41,648 | 1,336 | 78 | 4 |
| Exact duplicates | 23 | 4 | 60 | 10 |
| Near duplicates | 392 | 18 | 256 | 1,649 |
| **Kept** | 127,380 (314.7 MB) | 9,353 (56.8 MB) | 599,452 (3,077.4 MB) | **734,522 (3,436.7 MB)** |

Wikipedia loses many docs to boilerplate removal. Short stub articles (village or year pages) consist mostly of template lines shared by thousands of pages, and they fall under 200 characters once those lines are removed.

### 1.4 Tokenizer fertility (Qwen2.5 tokenizer, `scripts/fertility.py`)

| Text | Words | Tokens | Tokens / word | Bytes / token | Chars / token |
|---|---|---|---|---|---|
| Urdu (validation) | 1.79 M | 5.53 M | **3.09** | 2.69 | 1.52 |
| English (FineWeb-Edu sample) | 2.34 M | 3.17 M | 1.35 | 4.59 | 4.57 |

Urdu costs 2.3× more tokens per word than English. 1 M Urdu training tokens ≈ 2.7 MB of Urdu text, so the 1.25 B-token train split is far larger than the 120 M Urdu tokens CPT-main uses.

## 2. CPT mixes — `bakhat125/cpt-packed` (one config per mix)

English replay comes from `HuggingFaceFW/fineweb-edu` (`sample-10BT`, ODC-By), with a pool of 152.8 M tokens. Docs are tokenized with EOS appended, then concatenated and packed into 1,024-token blocks. Urdu and English are shuffled together.

| Config | Urdu tokens | English tokens | Urdu share | Blocks × 1024 | Trained on | Used for |
|---|---|---|---|---|---|---|
| `u50` | 16.0 M | 16.0 M | 0.50 | 31,246 | 30 M | Q1 ablation |
| `u70` | 22.4 M | 9.6 M | 0.70 | 31,249 | 30 M | Q1 ablation |
| `u90` | 28.8 M | 3.2 M | 0.90 | 31,244 | 30 M | Q1 ablation |
| `u100` | 32.0 M | 0 | 1.00 | 31,248 | (not trained; optional) | — |
| **`main`** | **120.0 M** | **40.0 M** | **0.75** | 156,227 | **150 M** | final CPT (25% replay) |
| `urdu_val`, `en_val` | — | — | — | 200 blocks each used | — | validation loss during CPT |

The guide proposed 40 M per ablation and 200 M for main. We lowered these (ablations 32 M built / 30 M trained; main 160 M built / 150 M trained) after measuring throughput on Kaggle T4 x2: 2,730 tokens/s, so 150 M tokens ≈ 15.3 h. All ablations use exactly the same budget, so Q1 stays a controlled comparison.

## 3. SFT data — `bakhat125/sft-bilingual` (`scripts/build_sft.py`)

Conversational `prompt`/`completion` format (ChatML via the Qwen template). Loss is computed **only on the assistant completion**, which we verified on 300 rows. Final size: **33,404 rows** (train 32,404 / validation 1,000).

| Bucket | Rows | Sources (licence) |
|---|---|---|
| Urdu general | 14,000 | Updesh `urd_Arab` reasoning/RC/math/creative/dialog tasks (`microsoft/Updesh_beta`, licence "other": see its card); Aya Dataset Urdu (Apache-2.0); Aya Collection Urdu (Apache-2.0) |
| English general | 10,001 | Alpaca-cleaned (`yahma/alpaca-cleaned`, CC BY 4.0); Dolly-15k non-summarization (CC BY-SA 3.0) |
| Translation (en↔ur) | 4,330 (2,237 with English instructions / 2,093 with Urdu instructions) | OPUS-100 en-ur (`Helsinki-NLP/opus-100`, licence unknown, research use), length/script filtered (2/3 en→ur); Updesh translation_enxx/xxen |
| Summarization | 3,473 (1,749 ur / 1,724 en) | UrSum (`mwz/ursum`, MIT); Dolly summarization; CNN/DailyMail (Apache-2.0) |
| Code-mixed (Urdu + English words) | 1,500 | rule-based: 2–4 Urdu words in a Urdu prompt replaced by common English equivalents (e.g. صحت مند → healthy) |
| Identity | 100 (50 ur / 50 en) | hand-written ("who are you", capabilities, limits) |

**Filters:**

| Filter | Rows dropped |
|---|---|
| Chat > 1024 tokens or answer > 900 tokens | 8,694 |
| Answer < 20 chars | 833 |
| Answer language ≠ prompt language (non-translation rows) | 178 |
| Duplicate prompt | 194 |
| **Eval decontamination:** any 8-gram overlap with the 60 eval prompts, references or translation sources | 239 |

**Known gaps:**
- **Translation shortfall:** we capped translation at 5,000 rows but only 4,330 clean pairs survived the filters.
- **Weaker code-mixing:** the code-mixed rows are rule-based, not natural code-switching. Real Roman-Urdu / Hinglish-style data is absent.
- **Noise:** 19 answers begin with a stray header ("steps:") inherited from the sources.

## 4. Evaluation data (`eval/prompts/eval_prompts.jsonl`)

60 hand-written prompts, 10 per task × language:

| Task | Urdu | English |
|---|---|---|
| QA | 10 | 10 |
| Summarization (164–196-word passages) | 10 | 10 |
| Translation (with references; ur→en and en→ur) | 10 | 10 |

- **QA subtypes:** explanatory 7, factual 6, reasoning 3, code-mixed 2, false-premise 2.
- **Isolation:** none of these appear in the training data (see the decontamination row above).
- **Perplexity:** measured on the held-out Urdu **test** split (1,000 docs, ≤ 2,048 tokens each) and on 2,000 FineWeb-Edu docs disjoint from the replay pool (`bakhat125/en-val-text`).

## 5. Known gaps and biases

- **Genre imbalance:** web text is 89% of the corpus by bytes (FineWeb-2), Wikipedia 9%, news 1.7%. There is little literature, poetry or religious prose, and almost no conversational or social-media Urdu.
- **No Roman Urdu:** everything is in Perso-Arabic script. Roman-Urdu input is out of distribution.
- **News bias:** the VOA articles reflect a US-government international-broadcaster perspective (2023–2025 news cycle).
- **Wikipedia:** it is skewed toward geography/biography stubs and is partly machine-generated.
- **Web noise:** FineWeb-2 is quality-filtered upstream but still contains SEO and commercial text.
- **Translated SFT:** many Urdu SFT rows (Updesh, Aya Collection) are machine-translated or synthetic. Their phrasing can be unidiomatic and they carry English-centric cultural assumptions.
- **No PII scrubbing:** we did no PII removal beyond what upstream datasets did. Public-figure names occur in news and Wikipedia.
- **Normalisation:** it maps Arabic code points to Urdu ones. This is right for Urdu but would distort embedded Arabic quotations.
