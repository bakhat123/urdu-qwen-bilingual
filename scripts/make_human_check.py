"""Blind human check of the LLM judge (guide §9.5): 20 random responses, model names hidden.

python scripts/make_human_check.py          -> results/human_check/sheet.csv (to fill) + key.json (do not open while scoring)
python scripts/make_human_check.py --score  -> Spearman/Pearson correlation of each rater with the judge
Each team member fills their own column (rater1 / rater2) with an overall 1-10 score.
"""
import csv, glob, json, os, random, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
D = f"{R}/human_check"; os.makedirs(D, exist_ok=True)
judge = lambda s: (s["correctness"] + s["helpfulness"] + s["fluency"] + s["language_consistency"]) / 4
if "--score" not in sys.argv:
    rows = [json.loads(l) for f in sorted(glob.glob(f"{R}/judge/point_*.jsonl")) for l in open(f, encoding="utf-8")]
    random.Random(7).shuffle(rows); pick = rows[:20]
    with open(f"{D}/sheet.csv", "w", newline="", encoding="utf-8") as g:
        w = csv.writer(g); w.writerow(["item", "task", "lang", "prompt", "reference", "response", "rater1", "rater2"])
        for i, r in enumerate(pick):
            w.writerow([i, r["task"], r["lang"], r["prompt"], r.get("reference") or "", r["response"], "", ""])
    json.dump([{"item": i, "model": r["model"], "id": r["id"], "judge": judge(r["scores"])} for i, r in enumerate(pick)],
              open(f"{D}/key.json", "w"), indent=1)
    print("wrote", D)
else:
    from scipy.stats import pearsonr, spearmanr
    key = {k["item"]: k for k in json.load(open(f"{D}/key.json"))}
    rows = list(csv.DictReader(open(f"{D}/sheet.csv", encoding="utf-8")))
    for rater in ["rater1", "rater2"]:
        pts = [(float(r[rater]), key[int(r["item"])]["judge"]) for r in rows if r[rater].strip()]
        if len(pts) > 2:
            h, j = zip(*pts)
            print(f"{rater}: n={len(pts)} spearman={spearmanr(h, j)[0]:.3f} pearson={pearsonr(h, j)[0]:.3f} "
                  f"mean human={sum(h)/len(h):.2f} mean judge={sum(j)/len(j):.2f}")
    both = [(float(r["rater1"]), float(r["rater2"])) for r in rows if r["rater1"].strip() and r["rater2"].strip()]
    if len(both) > 2:
        a, b = zip(*both)
        print(f"inter-rater: n={len(both)} spearman={spearmanr(a, b)[0]:.3f} pearson={pearsonr(a, b)[0]:.3f}")
        avg = [(x + y) / 2 for x, y in both]; jj = [key[int(r["item"])]["judge"] for r in rows if r["rater1"].strip() and r["rater2"].strip()]
        print(f"mean of raters vs judge: spearman={spearmanr(avg, jj)[0]:.3f} pearson={pearsonr(avg, jj)[0]:.3f}")
