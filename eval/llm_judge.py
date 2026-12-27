"""LLM-as-a-Judge with Google Gemini (free tier of Google AI Studio). Runs on a PC (CPU).

Pointwise:  python llm_judge.py point answers/answers_X.jsonl judged/judged_X.jsonl
Pairwise:   python llm_judge.py pair  answers/answers_A.jsonl answers/answers_B.jsonl judged/pair_A_vs_B.jsonl
Key: env GEMINI_API_KEY or file ~/.config/gemini_api_key.  Temperature 0, same prompt for all models,
JSON output. Pairwise order (A/B) is randomised per prompt with a fixed seed to cancel position bias.
Re-running skips prompts already judged (resumable under free-tier rate limits).
"""
import json, os, random, re, sys, time

from google import genai
from google.genai import types

MODEL = os.environ.get("JUDGE_MODEL", "gemini-3.5-flash-lite")
key = os.environ.get("GEMINI_API_KEY") or open(os.path.expanduser("~/.config/gemini_api_key")).read().strip()
client = genai.Client(api_key=key)

POINT = """You are a strict bilingual (Urdu–English) evaluator of an AI assistant's answer.
Task type: {task}. Prompt language: {lang}. Expected answer language: {target}.

[PROMPT]
{prompt}

[REFERENCE (may be empty; for QA it is a short key fact, for translation a reference translation)]
{reference}

[RESPONSE]
{response}

Score each criterion from 1 (very poor) to 10 (excellent):
- correctness: factually correct, no hallucination; for summaries, faithful to the passage; for false-premise questions, the premise must be corrected; for translation, meaning preserved.
- helpfulness: follows the instruction (e.g. length, format, task) and is useful.
- fluency: natural and grammatical in the expected language.
- language_consistency: written in the expected language ({target}); penalise unrequested switching of language or script.
Return ONLY JSON: {{"correctness": x, "helpfulness": x, "fluency": x, "language_consistency": x, "rationale": "<one or two sentences>"}}"""

PAIR = """You are a strict bilingual (Urdu–English) evaluator. Compare two AI assistant answers to the same prompt.
Task type: {task}. Expected answer language: {target}.

[PROMPT]
{prompt}

[REFERENCE (may be empty)]
{reference}

[ANSWER A]
{a}

[ANSWER B]
{b}

Judge overall quality: correctness/faithfulness first, then instruction following, fluency and answering in the expected language.
Do not prefer an answer because it is longer. Return ONLY JSON: {{"winner": "A" | "B" | "tie", "rationale": "<one or two sentences>"}}"""


def target(ex):
    if ex["task"] == "translation":
        return "Urdu" if ex["id"].startswith("tr_en2ur") else "English"
    return "Urdu" if ex["lang"] == "ur" else "English"


def call(prompt, tries=8):
    for i in range(tries):
        try:
            r = client.models.generate_content(
                model=MODEL, contents=prompt,
                config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"))
            return json.loads(re.search(r"\{.*\}", r.text, re.S).group())
        except Exception as e:
            wait = 60 if ("429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)) else 10 * (i + 1)
            print(f"  retry {i+1} in {wait}s: {str(e)[:120]}", flush=True)
            time.sleep(wait)
    raise RuntimeError("judge failed")


def done_ids(path):
    return {json.loads(l)["id"] for l in open(path, encoding="utf-8")} if os.path.exists(path) else set()


def pointwise(src, dst):
    done = done_ids(dst)
    with open(dst, "a", encoding="utf-8") as g:
        for line in open(src, encoding="utf-8"):
            ex = json.loads(line)
            if ex["id"] in done:
                continue
            s = call(POINT.format(task=ex["task"], lang=ex["lang"], target=target(ex), prompt=ex["prompt"],
                                  reference=ex.get("reference") or "", response=ex["response"] or "(empty)"))
            ex["scores"] = s; ex["judge"] = MODEL
            g.write(json.dumps(ex, ensure_ascii=False) + "\n"); g.flush()
            print(ex["id"], {k: v for k, v in s.items() if k != "rationale"}, flush=True)


def pairwise(src_a, src_b, dst):
    A = {json.loads(l)["id"]: json.loads(l) for l in open(src_a, encoding="utf-8")}
    B = {json.loads(l)["id"]: json.loads(l) for l in open(src_b, encoding="utf-8")}
    rng, done = random.Random(1234), done_ids(dst)
    with open(dst, "a", encoding="utf-8") as g:
        for pid, ea in A.items():
            swap = rng.random() < 0.5          # drawn for every prompt so order is reproducible
            if pid in done:
                continue
            eb = B[pid]
            first, second = (eb, ea) if swap else (ea, eb)
            s = call(PAIR.format(task=ea["task"], target=target(ea), prompt=ea["prompt"],
                                 reference=ea.get("reference") or "", a=first["response"], b=second["response"]))
            w = s.get("winner", "tie")
            if swap and w in ("A", "B"):
                w = "B" if w == "A" else "A"
            res = {"id": pid, "task": ea["task"], "lang": ea["lang"], "model_a": ea["model"], "model_b": eb["model"],
                   "winner": {"A": "model_a", "B": "model_b"}.get(w, "tie"), "swapped": swap,
                   "rationale": s.get("rationale", ""), "judge": MODEL}
            g.write(json.dumps(res, ensure_ascii=False) + "\n"); g.flush()
            print(pid, res["winner"], flush=True)


if __name__ == "__main__":
    os.makedirs(os.path.dirname(sys.argv[-1]) or ".", exist_ok=True)
    if sys.argv[1] == "point":
        pointwise(sys.argv[2], sys.argv[3])
    else:
        pairwise(sys.argv[2], sys.argv[3], sys.argv[4])
