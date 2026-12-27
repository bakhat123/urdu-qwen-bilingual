"""Create ~1.5k code-mixed Urdu prompts (Urdu with common English words, as Pakistanis often write) from
Aya Urdu prompts, using Gemini (free tier). The ORIGINAL human-written Urdu answer is kept as the target,
so the model learns: code-mixed Urdu question -> proper Urdu answer.

python scripts/make_codemixed.py USER [n=1500]
"""
import json, os, random, re, sys, time

from datasets import Dataset, load_dataset
from google import genai
from google.genai import types

sys.path.insert(0, os.path.dirname(__file__))
from normalize import normalize

user, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1500
MODEL = os.environ.get("JUDGE_MODEL", "gemini-3.5-flash-lite")
key = os.environ.get("GEMINI_API_KEY") or open(os.path.expanduser("~/.config/gemini_api_key")).read().strip()
client = genai.Client(api_key=key)
OUT = "data/codemixed.jsonl"

aya = load_dataset("CohereLabs/aya_dataset", split="train").filter(lambda x: x["language"] == "Urdu")
rows = [x for x in aya if 15 < len(x["inputs"]) < 400 and len(x["targets"]) > 40]
random.Random(7).shuffle(rows); rows = rows[:N]
done = {json.loads(l)["i"] for l in open(OUT, encoding="utf-8")} if os.path.exists(OUT) else set()
PROMPT = """Rewrite each Urdu question below as a Pakistani user would casually type it in code-mixed Urdu:
keep Urdu script and Urdu grammar, but replace 2-4 words with common English words written in Latin script
(e.g. "important", "explain", "please", "difference", "example", "best", "problem", "time").
Do not answer the questions. Do not change the meaning.
Return ONLY a JSON list of strings in the same order, one rewritten question per input.

QUESTIONS:
{qs}"""
B = 25
with open(OUT, "a", encoding="utf-8") as g:
    for s in range(0, len(rows), B):
        idx = [i for i in range(s, min(s + B, len(rows))) if i not in done]
        if not idx:
            continue
        qs = "\n".join(f"{k+1}. {rows[i]['inputs']}" for k, i in enumerate(idx))
        for t in range(6):
            try:
                r = client.models.generate_content(model=MODEL, contents=PROMPT.format(qs=qs),
                        config=types.GenerateContentConfig(temperature=0.7, response_mime_type="application/json"))
                out = json.loads(r.text)
                assert isinstance(out, list) and len(out) == len(idx)
                break
            except Exception as e:
                print("retry", t, str(e)[:100]); time.sleep(60 if "429" in str(e) else 10)
        else:
            continue
        for i, q in zip(idx, out):
            if re.search(r"[A-Za-z]{3,}", q):          # really code-mixed
                g.write(json.dumps({"i": i, "prompt": normalize(q), "answer": normalize(rows[i]["targets"]),
                                    "original": rows[i]["inputs"]}, ensure_ascii=False) + "\n")
        g.flush(); print(f"{s + B}/{len(rows)}", flush=True)
data = [json.loads(l) for l in open(OUT, encoding="utf-8")]
Dataset.from_list(data).push_to_hub(f"{user}/sft-codemixed", private=True)
print("pushed", len(data))
