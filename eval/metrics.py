"""Aggregate all evaluation results into report tables (Markdown + JSON).

python metrics.py --answers results/eval/answers --judged results/judge --ppl 'results/eval/ppl_*.jsonl' \
                  --lmeval 'results/eval/lm_eval_summary_*.json' --out results
 * judge mean ± std and bootstrap 95% CI per model × language × task
 * chrF++ / BLEU per translation direction (sacrebleu)
 * language-consistency rate
 * pairwise win/tie/loss and Wilcoxon signed-rank test (per-prompt mean judge score)
"""
import argparse, glob, json, os

import numpy as np
import sacrebleu
from scipy.stats import wilcoxon

from lang_consistency import expected_urdu, is_ur

CRIT = ["correctness", "helpfulness", "fluency", "language_consistency"]
ap = argparse.ArgumentParser()
ap.add_argument("--answers", default="answers"); ap.add_argument("--judged", default="judged")
ap.add_argument("--ppl", default="ppl.jsonl"); ap.add_argument("--lmeval", default="lm_eval_summary.json")
ap.add_argument("--out", default="results")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(0)


def boot_ci(x, n=2000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    m = rng.choice(x, (n, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


res, md = {}, []
# ---------------- objective metrics from answers
for f in sorted(glob.glob(f"{a.answers}/answers_*.jsonl")):
    name = os.path.basename(f)[8:-6]; rows = load(f); r = res.setdefault(name, {})
    r["lang_consistency"] = float(np.mean([is_ur(x["response"]) == expected_urdu(x) for x in rows]))
    for d in ["en2ur", "ur2en"]:
        tr = [x for x in rows if x["id"].startswith(f"tr_{d}")]
        hyp, ref = [x["response"] for x in tr], [[x["reference"] for x in tr]]
        r[f"chrf_{d}"] = sacrebleu.corpus_chrf(hyp, ref, word_order=2).score
        r[f"bleu_{d}"] = sacrebleu.corpus_bleu(hyp, ref, tokenize="intl").score

# ---------------- judge scores
per_prompt = {}
for f in sorted(glob.glob(f"{a.judged}/point_*.jsonl")):
    name = os.path.basename(f)[6:-6]; rows = load(f); r = res.setdefault(name, {})
    score = lambda x: np.mean([float(x["scores"][c]) for c in CRIT])
    per_prompt[name] = {x["id"]: score(x) for x in rows}
    for c in CRIT:
        r[f"judge_{c}"] = float(np.mean([float(x["scores"][c]) for x in rows]))
    allm = [score(x) for x in rows]
    r["judge_mean"], r["judge_std"], r["judge_ci"] = float(np.mean(allm)), float(np.std(allm)), boot_ci(allm)
    for lang in ["ur", "en"]:
        v = [score(x) for x in rows if x["lang"] == lang]
        r[f"judge_{lang}"], r[f"judge_{lang}_ci"] = float(np.mean(v)), boot_ci(v)
    for task in ["qa", "summarization", "translation"]:
        for lang in ["ur", "en"]:
            v = [score(x) for x in rows if x["task"] == task and x["lang"] == lang]
            r[f"judge_{task}_{lang}"] = float(np.mean(v)); r[f"judge_{task}_{lang}_std"] = float(np.std(v))
        r[f"judge_{task}"] = float(np.mean([score(x) for x in rows if x["task"] == task]))

# ---------------- pairwise
pairs = {}
for f in sorted(glob.glob(f"{a.judged}/pair_*.jsonl")):
    rows = load(f); key = os.path.basename(f)[5:-6]; p = {}
    for lang in ["all", "ur", "en"]:
        s = [x for x in rows if lang == "all" or x["lang"] == lang]
        p[lang] = {k: sum(x["winner"] == k for x in s) for k in ["model_a", "tie", "model_b"]}
    p["model_a"], p["model_b"] = rows[0]["model_a"], rows[0]["model_b"]
    na, nb = p["model_a"].split("/")[-1], p["model_b"].split("/")[-1]
    if na in per_prompt and nb in per_prompt:
        ids = sorted(set(per_prompt[na]) & set(per_prompt[nb]))
        d = [per_prompt[na][i] - per_prompt[nb][i] for i in ids]
        try:
            p["wilcoxon_p"] = float(wilcoxon(d).pvalue)
        except ValueError:
            p["wilcoxon_p"] = 1.0
    pairs[key] = p

# ---------------- PPL / lm-eval
for pf in sorted(glob.glob(a.ppl)):          # --ppl / --lmeval accept glob patterns (one file per eval phase)
    for x in load(pf):
        res.setdefault(x["model"].split("/")[-1], {}).update({k: v for k, v in x.items() if k not in ("model", "minutes")})
for lf in sorted(glob.glob(a.lmeval)):
    for name, v in json.load(open(lf)).items():
        res.setdefault(name, {}).update(v)

json.dump({"models": res, "pairwise": pairs}, open(f"{a.out}/all_results.json", "w"), indent=2)


def table(cols, names, title):
    md.append(f"\n### {title}\n\n| Model | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))
    for n in names:
        r = res.get(n, {})
        cells = []
        for c in cols:
            v = r.get(c)
            cells.append("—" if v is None else (f"{v:.3f}" if isinstance(v, float) and abs(v) < 10 else
                                                 f"{v:.2f}" if isinstance(v, float) else str(v)))
        md.append(f"| {n} | " + " | ".join(cells) + " |")


names = list(res)
table(["urdu_ppl", "urdu_bpb", "english_ppl", "english_bpb", "hellaswag", "arc_easy", "arc_challenge", "piqa",
       "winogrande", "belebele_urd_Arab"], names, "Perplexity and benchmarks")
table(["judge_ur", "judge_en", "judge_qa", "judge_summarization", "judge_translation", "chrf_en2ur", "chrf_ur2en",
       "bleu_en2ur", "bleu_ur2en", "lang_consistency"], [n for n in names if "judge_mean" in res[n] or "chrf_en2ur" in res[n]],
      "Generation quality (judge 1–10)")
md.append("\n### Pairwise (LLM judge, randomised A/B order)\n\n| A vs B | lang | A wins | ties | B wins | Wilcoxon p |\n|---|---|---|---|---|---|")
for k, p in pairs.items():
    for lang in ["all", "ur", "en"]:
        q = p[lang]
        md.append(f"| {p['model_a'].split('/')[-1]} vs {p['model_b'].split('/')[-1]} | {lang} | {q['model_a']} | "
                  f"{q['tie']} | {q['model_b']} | {p.get('wilcoxon_p', float('nan')):.3f} |")
open(f"{a.out}/tables.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
