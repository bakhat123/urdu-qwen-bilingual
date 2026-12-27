"""Make report figures from results/logs/*/log_history.json and results/eval/ppl_*.jsonl."""
import json, glob, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(__file__), "..", "results"); F = os.path.join(R, "..", "report", "figures")
os.makedirs(F, exist_ok=True)
def H(n): return json.load(open(f"{R}/logs/{n}/log_history.json"))
def series(h, k): pts = [(x["step"], x[k]) for x in h if k in x]; return zip(*pts) if pts else ([], [])

# 1. CPT curves: main + ablations, Urdu and English held-out loss
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for n, c in [("cpt-main", "#1f4e79"), ("cpt-u50", "#9ecae1"), ("cpt-u70", "#4292c6"), ("cpt-u90", "#08306b")]:
    h = H(n)
    for i, k in enumerate(["eval_urdu_loss", "eval_english_loss"]):
        s, v = series(h, k); tok = [x * 131072 / 1e6 for x in s]
        ax[i].plot(tok, v, label=n.replace("cpt-", "") + (" (75/25)" if n == "cpt-main" else ""), color=c, ls="-" if n == "cpt-main" else "--", marker=".")
for i, t in enumerate(["Urdu held-out loss", "English held-out loss"]):
    ax[i].set_title(t); ax[i].set_xlabel("training tokens (M)"); ax[i].set_ylabel("loss"); ax[i].grid(alpha=.3)
ax[0].legend(); fig.tight_layout(); fig.savefig(f"{F}/cpt_curves.png", dpi=150)

# 2. SFT curves
fig, ax = plt.subplots(figsize=(5, 3.4))
for n, c in [("sft-direct", "#d95f02"), ("cpt-sft", "#1b9e77")]:
    h = H(n); s, v = series(h, "loss"); ax.plot(s, v, color=c, alpha=.35)
    s, v = series(h, "eval_loss"); ax.plot(s, v, color=c, marker="o", label=f"{n} (eval)")
ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.set_title("SFT loss (train faint, eval bold)"); ax.grid(alpha=.3); ax.legend()
fig.tight_layout(); fig.savefig(f"{F}/sft_curves.png", dpi=150)

# 3. Q1: PPL vs Urdu share
ppl = {}
for f in glob.glob(f"{R}/eval/ppl_*.jsonl"):
    for l in open(f): d = json.loads(l); ppl[d["model"].split("/")[-1]] = d
xs = [50, 70, 75, 90]; names = ["qwen05b-cpt-u50", "qwen05b-cpt-u70", "qwen05b-cpt-main", "qwen05b-cpt-u90"]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for i, k in enumerate(["urdu_ppl", "english_ppl"]):
    ys = [ppl[n][k] for n in names]
    ax[i].plot([50, 70, 90], [ys[0], ys[1], ys[3]], "o--", color="#4292c6", label="ablation (30M tok)")
    ax[i].plot([75], [ys[2]], "s", color="#1f4e79", ms=9, label="main (150M tok)")
    ax[i].axhline(ppl["Qwen2.5-0.5B"][k], color="grey", ls=":", label="base")
    ax[i].set_xlabel("Urdu share of CPT mix (%)"); ax[i].set_title({"urdu_ppl": "Urdu perplexity", "english_ppl": "English perplexity"}[k]); ax[i].grid(alpha=.3)
ax[0].legend(); fig.tight_layout(); fig.savefig(f"{F}/q1_ppl_vs_share.png", dpi=150)
print("figures ->", F, os.listdir(F))

# 4. Pairwise win rates split by language
res = json.load(open(f"{R}/all_results.json"))["pairwise"]
fig, ax = plt.subplots(figsize=(8, 2.9)); labels = []; y = 0
for key, p in res.items():
    opp = p["model_b"].split("/")[-1].replace("qwen05b-", "")
    for lang in ["ur", "en", "all"]:
        c = p[lang]; n = sum(c.values())
        a, t, b = (c["model_a"] / n, c["tie"] / n, c["model_b"] / n)
        ax.barh(y, a, color="#1b9e77"); ax.barh(y, t, left=a, color="#cccccc"); ax.barh(y, b, left=a + t, color="#d95f02")
        ax.text(a / 2, y, c["model_a"], ha="center", va="center", color="white", fontsize=8)
        ax.text(a + t + b / 2, y, c["model_b"], ha="center", va="center", color="white", fontsize=8)
        labels.append(f"vs {opp} ({lang})"); y += 1
    y += 0.5
ax.set_yticks([i if i < 3 else i + 0.5 for i in range(len(labels))]); ax.set_yticklabels(labels); ax.invert_yaxis()
ax.set_xlim(0, 1); ax.set_xlabel("share of prompts — green: CPT→SFT wins · grey: tie · orange: opponent wins")
fig.tight_layout(); fig.savefig(f"{F}/pairwise.png", dpi=150)
print("pairwise figure done")
