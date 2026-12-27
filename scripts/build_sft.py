"""Phase 4 (Kaggle CPU notebook N4): build the bilingual SFT dataset (~35k prompt/completion rows).

python build_sft.py --user USER --eval_prompts eval_prompts.jsonl [--codemixed USER/sft-codemixed]

Target mix                         share    rows   sources
  Urdu general                      40 %   ~14k   Aya (human, all Urdu rows), Aya collection (sample), Updesh urd_Arab tasks
  English general                   30 %  ~10.5k  Alpaca-cleaned, Dolly-15k (non-summarization)
  Translation ur<->en               15 %    ~5k   Updesh translation_enxx / translation_xxen, OPUS-100 en-ur (filtered)
  Summarization ur->ur, en->en      10 %  ~3.5k   UrSum (BBC Urdu), Dolly summarization, CNN/DailyMail
  Code-mixed Urdu -> Urdu answer    ~4 %  ~1.5k   Aya Urdu prompts rewritten code-mixed (Gemini) - optional input dataset
  Identity                          <1 %   ~100   hand-written templates
Rules: Urdu prompt -> Urdu answer, English -> English (translation excepted); normalize() on Urdu;
drop answers < 20 chars, rows > 1024 tokens or answers > 900 tokens; drop duplicate prompts;
decontaminate against the 60 eval prompts (8-gram overlap); seed 42.
"""
import argparse, collections, json, random

import pandas as pd
import regex
from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from normalize import normalize

ap = argparse.ArgumentParser()
ap.add_argument("--user", required=True)
ap.add_argument("--eval_prompts", required=True)
ap.add_argument("--codemixed", default=None)
ap.add_argument("--n_val", type=int, default=1000)
a = ap.parse_args()
random.seed(42)

SYS_UR = "آپ ایک مددگار اردو اور انگریزی بولنے والے اسسٹنٹ ہیں۔ صارف جس زبان میں سوال کرے، اسی زبان میں جواب دیں۔"
SYS_EN = "You are a helpful bilingual Urdu–English assistant. Reply in the language of the user's request."
AR, L = regex.compile(r"\p{Script=Arabic}"), regex.compile(r"\p{L}")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
stats = collections.Counter()


def is_ur(t):
    n = len(L.findall(t))
    return n > 0 and len(AR.findall(t)) / n > 0.5


def make(q, ans, lang, task, src):
    if lang == "ur" or task == "translation":
        q, ans = normalize(q), normalize(ans)
    sys_p = SYS_UR if lang == "ur" else SYS_EN
    return {"prompt": [{"role": "system", "content": sys_p}, {"role": "user", "content": q.strip()}],
            "completion": [{"role": "assistant", "content": ans.strip()}], "lang": lang, "task": task, "source": src}


def sample(lst, k):
    lst = list(lst); random.shuffle(lst); return lst[:k]


cats = collections.defaultdict(list)   # category -> rows

# ---------------- Urdu general
aya = load_dataset("CohereLabs/aya_dataset", split="train").filter(lambda x: x["language"] == "Urdu")
cats["ur_general"] += [make(x["inputs"], x["targets"], "ur", "general", "aya_dataset") for x in aya]
aya_ur_prompts = [x["inputs"] for x in aya]
stats["aya_dataset_urdu"] = len(aya)

try:   # templated / translated collection: take a diverse sample from the first shards
    ac = load_dataset("CohereLabs/aya_collection_language_split", "urdu", split="train", streaming=True)
    buf = collections.defaultdict(list)
    for i, x in enumerate(ac):
        if len(buf[x["dataset_name"]]) < 400 and x["task_type"] != "summarization":
            buf[x["dataset_name"]].append(x)
        if i > 400_000:
            break
    pool = [x for v in buf.values() for x in v]
    cats["ur_general"] += [make(x["inputs"], x["targets"], "ur", "general", "aya_collection") for x in sample(pool, 3000)]
    stats["aya_collection_sources"] = len(buf)
except Exception as e:
    print("aya_collection skipped:", e)


def updesh(task, n, keep_sys=False):
    """Updesh rows: messages = [system, user, assistant, ...]; take the first exchange.
    General tasks: the system text is a generic English preamble -> dropped (the user turn holds the task).
    Translation tasks: the system text IS the instruction -> prepended to the user turn."""
    p = hf_hub_download("microsoft/Updesh_beta", f"{task}/urd_Arab-00000-of-00001.parquet", repo_type="dataset")
    out = []
    for m in pd.read_parquet(p)["messages"]:
        m = list(m)
        sys_t = " ".join(x["content"] for x in m if x["role"] == "system").strip()
        users = [i for i, x in enumerate(m) if x["role"] == "user"]
        if not users:
            continue
        u = users[0]
        asst = next((x["content"] for x in m[u + 1:] if x["role"] == "assistant"), None)
        if not asst:
            continue
        q = (sys_t + "\n\n" + m[u]["content"]) if (sys_t and keep_sys) else m[u]["content"]
        out.append((q, asst))
    return sample(out, n)


UPDESH_GENERAL = ["rc", "creative_writing", "analytical_reasoning", "causal_reasoning", "logical_reasoning",
                  "multihop_reasoning", "cultural_multihop_reasoning", "brain_teaser", "dialog_gen", "fermi",
                  "mcq", "math", "text_classification", "fs_cot_flow"]
need = max(0, 14000 - len(cats["ur_general"]))
per_task = int(2.2 * need / len(UPDESH_GENERAL)) + 1   # oversample: ~half are dropped as > 1024 tokens
for t in UPDESH_GENERAL:
    try:
        cats["ur_general"] += [make(q, ans, "ur", "general", f"updesh_{t}") for q, ans in updesh(t, per_task)]
    except Exception as e:
        print("updesh", t, "skipped:", e)

# ---------------- English general
for x in load_dataset("yahma/alpaca-cleaned", split="train").shuffle(seed=1).select(range(6000)):
    cats["en_general"].append(make(x["instruction"] + ("\n\n" + x["input"] if x["input"] else ""), x["output"],
                                   "en", "general", "alpaca_cleaned"))
dolly = load_dataset("databricks/databricks-dolly-15k", split="train").shuffle(seed=1)
dolly_gen = dolly.filter(lambda x: x["category"] != "summarization")
for x in dolly_gen.select(range(4500)):
    cats["en_general"].append(make(x["instruction"] + ("\n\n" + x["context"] if x["context"] else ""), x["response"],
                                   "en", "general", "dolly"))

# ---------------- Translation (both directions, instruction language mixed)
EN2UR = ["Translate the following sentence into Urdu:\n{s}", "Translate into Urdu: {s}",
         "درج ذیل انگریزی جملے کا اردو میں ترجمہ کریں:\n{s}", "اس کا اردو ترجمہ کریں: {s}"]
UR2EN = ["درج ذیل جملے کا انگریزی میں ترجمہ کریں:\n{s}", "انگریزی میں ترجمہ کریں: {s}",
         "Translate the following Urdu text into English:\n{s}", "Translate into English: {s}"]
for t, n, lang in [("translation_enxx", 1500, "en"), ("translation_xxen", 1500, "ur")]:
    try:
        cats["translation"] += [make(q, ans, lang, "translation", f"updesh_{t}") for q, ans in updesh(t, n, keep_sys=True)]
    except Exception as e:
        print("updesh", t, "skipped:", e)
opus = load_dataset("Helsinki-NLP/opus-100", "en-ur", split="train").shuffle(seed=3).select(range(60000))
pairs = []
for x in opus:
    en, ur = x["translation"]["en"].strip(), x["translation"]["ur"].strip()
    if 6 <= len(en.split()) <= 40 and 0.5 < len(ur.split()) / max(1, len(en.split())) < 2.0 and is_ur(ur) \
            and not is_ur(en) and en[-1:] in ".?!":
        pairs.append((en, ur))
pairs = sample(pairs, 3000)
for i, (en, ur) in enumerate(pairs):
    if i % 3 != 2:                     # 2/3 en->ur (Updesh en->ur documents are mostly too long)
        cats["translation"].append(make(random.choice(EN2UR).format(s=en), ur, "en", "translation", "opus100"))
    else:
        cats["translation"].append(make(random.choice(UR2EN).format(s=ur), en, "ur", "translation", "opus100"))

# ---------------- Summarization
SUM_UR = ["درج ذیل متن کا خلاصہ لکھیں:\n\n{t}", "اس خبر کا مختصر خلاصہ چند جملوں میں بیان کریں:\n\n{t}",
          "مندرجہ ذیل مضمون کا خلاصہ اردو میں لکھیں:\n\n{t}"]
SUM_EN = ["Summarize the following text:\n\n{t}", "Write a short summary of this article:\n\n{t}",
          "Summarize the passage below in a few sentences:\n\n{t}"]
ursum = load_dataset("mwz/ursum", split="train").shuffle(seed=4)
k = 0
for x in ursum:
    if 80 <= len(x["text"].split()) <= 550 and len(x["summary"]) > 40:
        cats["summarization"].append(make(random.choice(SUM_UR).format(t=x["text"]), x["summary"], "ur",
                                          "summarization", "ursum")); k += 1
    if k >= 1750:
        break
for x in dolly.filter(lambda x: x["category"] == "summarization"):
    cats["summarization"].append(make(random.choice(SUM_EN).format(t=x["context"]) +
                                      ("" if not x["instruction"] else f"\n\n({x['instruction']})"),
                                      x["response"], "en", "summarization", "dolly"))
cnn = load_dataset("abisee/cnn_dailymail", "3.0.0", split="train", streaming=True)
k, n_en_sum = 0, max(0, 1750 - sum(r["source"] == "dolly" for r in cats["summarization"]))
for x in cnn:
    if 150 <= len(x["article"].split()) <= 500:
        cats["summarization"].append(make(random.choice(SUM_EN).format(t=x["article"]), x["highlights"], "en",
                                          "summarization", "cnn_dailymail")); k += 1
    if k >= n_en_sum:
        break

# ---------------- Code-mixed (optional, generated on the PC with scripts/make_codemixed.py)
if a.codemixed:
    try:
        cm = load_dataset(a.codemixed, split="train")
        cats["codemixed"] += [make(x["prompt"], x["answer"], "ur", "codemixed", "aya_codemixed") for x in cm]
    except Exception as e:
        print("code-mixed skipped:", e)

# ---------------- Identity
ID_Q_UR = ["آپ کون ہیں؟", "آپ کا نام کیا ہے؟", "آپ کو کس نے بنایا؟", "اپنا تعارف کروائیں۔", "کیا آپ انسان ہیں؟",
           "آپ کون سی زبانیں بول سکتے ہیں؟", "آپ کیا کیا کام کر سکتے ہیں؟", "تم کون ہو؟", "آپ کس ماڈل پر مبنی ہیں؟",
           "کیا آپ اردو سمجھتے ہیں؟"]
ID_A_UR = ["میں ایک دو لسانی (اردو اور انگریزی) مصنوعی ذہانت کا اسسٹنٹ ہوں جسے Qwen2.5-0.5B ماڈل پر اردو متن کی "
           "مزید تربیت اور ہدایات پر فائن ٹیوننگ کے ذریعے ایک یونیورسٹی پروجیکٹ میں تیار کیا گیا ہے۔ میں سوالات کے جواب "
           "دینے، خلاصہ لکھنے اور اردو انگریزی ترجمے میں مدد کر سکتا ہوں۔ میں انسان نہیں ہوں اور مجھ سے غلطیاں ہو سکتی ہیں۔"]
ID_Q_EN = ["Who are you?", "What is your name?", "Who created you?", "Introduce yourself.", "Are you a human?",
           "What languages can you speak?", "What can you do?", "Which model are you based on?",
           "Can you speak Urdu?", "Tell me about yourself."]
ID_A_EN = ["I am a bilingual Urdu–English AI assistant. I was built in a university project by continuing the "
           "pre-training of Qwen2.5-0.5B on Urdu text and then fine-tuning it on instructions. I can answer "
           "questions, write summaries and translate between Urdu and English. I am not a human and I can make mistakes."]
for _ in range(5):
    for q in ID_Q_UR:
        cats["identity"].append(make(q, ID_A_UR[0], "ur", "identity", "handwritten"))
    for q in ID_Q_EN:
        cats["identity"].append(make(q, ID_A_EN[0], "en", "identity", "handwritten"))

# ---------------- Rule-based code-mixing (used when no Gemini-generated code-mixed set is given)
# Urdu word -> English word that Pakistani users commonly type in Latin script inside Urdu sentences.
CM = {"صحت مند": "healthy", "اہم": "important", "وضاحت": "explain", "مسئلہ": "problem", "مسائل": "problems", "وقت": "time",
      "بہترین": "best", "فرق": "difference", "مثال": "example", "مثالیں": "examples", "طریقہ": "method",
      "طریقے": "methods", "فائدے": "benefits", "فوائد": "benefits", "نقصانات": "disadvantages", "معلومات": "information",
      "تعلیم": "education", "صحت": "health", "کمپیوٹر": "computer", "موبائل": "mobile", "حکومت": "government",
      "کاروبار": "business", "منصوبہ": "plan", "تفصیل": "detail", "خلاصہ": "summary", "سوال": "question",
      "جواب": "answer", "مختصر": "short", "آسان": "easy", "مشکل": "difficult", "ضروری": "necessary",
      "کام": "work", "دفتر": "office", "امتحان": "exam", "استاد": "teacher", "طالب علم": "student",
      "طلبہ": "students", "یونیورسٹی": "university", "ہسپتال": "hospital", "ڈاکٹر": "doctor", "پیسے": "money",
      "قیمت": "price", "ملازمت": "job", "نوکری": "job", "تجربہ": "experience", "مقصد": "purpose", "نتیجہ": "result",
      "وجہ": "reason", "وجوہات": "reasons", "حل": "solution", "تجاویز": "tips", "مشورہ": "advice", "فہرست": "list",
      "تاریخ": "history", "زبان": "language", "ملک": "country", "شہر": "city", "دنیا": "world", "پانی": "water",
      "کھانا": "food", "ٹیکنالوجی": "technology", "سائنس": "science", "انٹرنیٹ": "internet"}
CM_RE = regex.compile(r"(?<!\p{L})(" + "|".join(sorted(map(regex.escape, CM), key=len, reverse=True)) + r")(?!\p{L})")


def code_mix(q, rng):
    hits = list(CM_RE.finditer(q))
    if len(hits) < 2:
        return None
    chosen = {m.start() for m in rng.sample(hits, min(len(hits), rng.randint(2, 4)))}
    return CM_RE.sub(lambda m: CM[m.group(1)] if m.start() in chosen else m.group(1), q)


# ---------------- filtering
evals = [json.loads(l) for l in open(a.eval_prompts, encoding="utf-8")]


def ngrams(t, n=8):
    w = normalize(t).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


eval_ngrams = set()
for e in evals:
    eval_ngrams |= ngrams(e["prompt"]) | ngrams(e.get("reference") or "")
eval_sources = {normalize(e["source"]) for e in evals if e.get("source")}

CAP = {"ur_general": 14000, "en_general": 10500, "translation": 5000, "summarization": 3500, "codemixed": 1500}
final, seen, overflow = [], set(), []
order = [c for c in cats if c != "codemixed"] + ["codemixed"]
for cat in order:
    rows = cats[cat]
    if cat == "codemixed" and not rows:
        rng = random.Random(11)
        for r in overflow:
            q = code_mix(r["prompt"][1]["content"], rng)
            if q:
                rows.append({**r, "prompt": [r["prompt"][0], {"role": "user", "content": q}],
                             "task": "codemixed", "source": r["source"] + "+rule_codemix"})
        stats["codemixed_mode"] = "rule-based"
    kept = 0
    random.shuffle(rows)                 # so the cap keeps a random mix of sources
    for i, r in enumerate(rows):
        if kept >= CAP.get(cat, 10**9):
            if cat == "ur_general":
                overflow.extend(rows[i:])
            break
        q, ans = r["prompt"][1]["content"], r["completion"][0]["content"]
        if len(ans) < 20 and r["task"] != "translation":
            stats["drop_short_answer"] += 1; continue
        if r["task"] not in ("translation",) and is_ur(ans) != (r["lang"] == "ur"):
            stats["drop_lang_mismatch"] += 1; continue
        key = " ".join(q.split()).lower()
        if r["task"] != "identity" and key in seen:
            stats["drop_dup_prompt"] += 1; continue
        if (ngrams(q) | ngrams(ans)) & eval_ngrams or any(s in q for s in eval_sources):
            stats["drop_eval_contamination"] += 1; continue
        n_ans = len(tok(ans).input_ids)
        n_all = len(tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=True))
        if n_ans > 900 or n_all > 1024:
            stats["drop_too_long"] += 1; continue
        seen.add(key); final.append(r); kept += 1
    stats[f"kept_{cat}"] = kept

random.shuffle(final)
val, train = final[:a.n_val], final[a.n_val:]
DatasetDict({"train": Dataset.from_list(train), "validation": Dataset.from_list(val)}).push_to_hub(
    f"{a.user}/sft-bilingual", private=True)
summary = {"total": len(final), "train": len(train), "validation": len(val), **stats,
           "by_task_lang": collections.Counter(f"{r['task']}/{r['lang']}" for r in final),
           "by_source": collections.Counter(r["source"] for r in final)}
json.dump(summary, open("sft_stats.json", "w"), indent=2, ensure_ascii=False)
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj="sft_stats.json", path_in_repo="sft_stats.json",
                    repo_id=f"{a.user}/sft-bilingual", repo_type="dataset")
print(json.dumps(summary, indent=2, ensure_ascii=False))
