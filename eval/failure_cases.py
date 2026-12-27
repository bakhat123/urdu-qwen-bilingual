"""Pick candidate failure cases for report §6 from judged answers.

python failure_cases.py judged/judged_*.jsonl > results/failure_cases.md
Flags per response: low judge correctness (hallucination / unfaithful summary), wrong output language
(code-switching), heavy repetition (degenerate loops), empty answer, false-premise not corrected.
"""
import collections, json, sys

from lang_consistency import expected_urdu, is_ur


def repetition(t, n=4):
    w = t.split()
    grams = [" ".join(w[i:i + n]) for i in range(len(w) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


rows = [json.loads(l) for f in sys.argv[1:] for l in open(f, encoding="utf-8")]
cases = []
for r in rows:
    s, t, tags = r["scores"], r["response"] or "", []
    if not t.strip():
        tags.append("empty")
    if float(s["correctness"]) <= 3:
        tags.append("hallucination/unfaithful" if r["task"] != "translation" else "translation error")
    if is_ur(t) != expected_urdu(r):
        tags.append("wrong language / code-switching")
    if repetition(t) > 0.3:
        tags.append("repetition")
    if r.get("subtype") == "false-premise" and float(s["correctness"]) <= 5:
        tags.append("false premise accepted")
    if tags:
        cases.append((float(s["correctness"]) + float(s["helpfulness"]), r, tags))

cases.sort(key=lambda x: x[0])
print("# Failure-case candidates\n")
print("Counts by tag and model:\n")
cnt = collections.Counter((r["model"].split("/")[-1], tag) for _, r, tags in cases for tag in tags)
for (m, tag), c in sorted(cnt.items()):
    print(f"- {m}: {tag} × {c}")
for _, r, tags in cases[:40]:
    print(f"\n## {r['id']} — {r['model'].split('/')[-1]} — {', '.join(tags)}\n")
    print(f"**Prompt:** {r['prompt'][:600]}\n\n**Response:** {(r['response'] or '')[:800]}\n\n"
          f"**Judge:** {r['scores']}\n\n**English gloss:** _(to write)_")
