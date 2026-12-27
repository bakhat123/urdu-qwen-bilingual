"""Collect lm-eval-harness result JSONs (results/<name>/**/results_*.json) into one summary file."""
import glob, json, os, sys

out, root = {}, sys.argv[1] if len(sys.argv) > 1 else "lm_eval"
for f in glob.glob(f"{root}/*/**/results_*.json", recursive=True):
    name = os.path.relpath(f, root).split(os.sep)[0]
    for task, v in json.load(open(f))["results"].items():
        acc = v.get("acc_norm,none", v.get("acc,none"))
        if acc is not None:
            out.setdefault(name, {})[task] = round(100 * acc, 2)
json.dump(out, open("lm_eval_summary.json", "w"), indent=2)
print(json.dumps(out, indent=2))
