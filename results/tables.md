
### Perplexity and benchmarks

| Model | urdu_ppl | urdu_bpb | english_ppl | english_bpb | hellaswag | arc_easy | arc_challenge | piqa | winogrande | belebele_urd_Arab |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 12.91 | 1.367 | 13.84 | 0.809 | 51.00 | 59.70 | 33.60 | 70.60 | 56.60 | 28.56 |
| Qwen2.5-0.5B | 12.14 | 1.335 | 13.16 | 0.793 | 49.40 | 59.40 | 32.20 | 70.60 | 57.30 | 23.67 |
| qwen05b-cpt-sft | 4.050 | 0.748 | 15.70 | 0.847 | 49.70 | 60.30 | 32.80 | 69.60 | 55.80 | 32.56 |
| qwen05b-sft-direct | 7.226 | 1.057 | 15.15 | 0.837 | 50.10 | 58.70 | 33.20 | 70.90 | 56.90 | 35.00 |
| qwen05b-cpt-main | 3.642 | 0.691 | 13.89 | 0.810 | 48.10 | 62.90 | 32.20 | 70.10 | 56.50 | 28.56 |
| qwen05b-cpt-u50 | 5.007 | 0.861 | 13.55 | 0.802 | 50.50 | 62.40 | 31.60 | 70.10 | 57.30 | 25.78 |
| qwen05b-cpt-u70 | 4.790 | 0.837 | 13.66 | 0.805 | 48.00 | 60.50 | 31.80 | 69.60 | 57.40 | 25.00 |
| qwen05b-cpt-u90 | 4.613 | 0.817 | 14.01 | 0.812 | 47.40 | 60.10 | 31.50 | 68.80 | 57.50 | 24.00 |

### Generation quality (judge 1–10)

| Model | judge_ur | judge_en | judge_qa | judge_summarization | judge_translation | chrf_en2ur | chrf_ur2en | bleu_en2ur | bleu_ur2en | lang_consistency |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 3.133 | 6.375 | 5.237 | 5.388 | 3.638 | 8.150 | 21.55 | 1.454 | 1.887 | 0.800 |
| Qwen2.5-0.5B | 1.800 | 5.242 | 3.950 | 5.438 | 1.175 | 3.302 | 2.217 | 0.108 | 0.066 | 0.733 |
| qwen05b-cpt-sft | 5.658 | 7.267 | 5.688 | 7.588 | 6.112 | 29.19 | 50.04 | 13.27 | 33.21 | 0.967 |
| qwen05b-sft-direct | 4.217 | 6.575 | 5.438 | 7.075 | 3.675 | 15.76 | 25.71 | 1.936 | 13.74 | 0.917 |

### Pairwise (LLM judge, randomised A/B order)

| A vs B | lang | A wins | ties | B wins | Wilcoxon p |
|---|---|---|---|---|---|
| qwen05b-cpt-sft vs Qwen2.5-0.5B-Instruct | all | 24 | 22 | 14 | 0.000 |
| qwen05b-cpt-sft vs Qwen2.5-0.5B-Instruct | ur | 15 | 13 | 2 | 0.000 |
| qwen05b-cpt-sft vs Qwen2.5-0.5B-Instruct | en | 9 | 9 | 12 | 0.000 |
| qwen05b-cpt-sft vs qwen05b-sft-direct | all | 16 | 33 | 11 | 0.000 |
| qwen05b-cpt-sft vs qwen05b-sft-direct | ur | 8 | 19 | 3 | 0.000 |
| qwen05b-cpt-sft vs qwen05b-sft-direct | en | 8 | 14 | 8 | 0.000 |
