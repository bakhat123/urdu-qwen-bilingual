"""Line- and document-level cleaning of an Urdu JSONL file ({"source","text",...}).

python clean_filter.py raw/in.jsonl clean/out.jsonl  -> prints removal statistics as JSON
"""
import collections, json, sys

import regex

from normalize import normalize

AR = regex.compile(r"[\p{Script=Arabic}&&\p{L}]", regex.V1)
LET = regex.compile(r"\p{L}")
BOILER = ["مزید پڑھیں", "شیئر کریں", "جملہ حقوق محفوظ", "تبصرہ کریں", "یہ بھی پڑھیں",
          "ہمیں فالو کریں", "Read more", "Follow us", "Subscribe", "Copyright"]
stats = collections.Counter()


def urdu_ratio(s):
    n = len(LET.findall(s))
    return len(AR.findall(s)) / n if n else 0.0


def clean_doc(text):
    text = normalize(text)
    kept = []
    for line in text.split("\n"):
        if len(line) < 120 and any(b in line for b in BOILER):
            stats["boiler_lines"] += 1; continue
        if line and urdu_ratio(line) < 0.6:
            stats["non_urdu_lines"] += 1; continue
        kept.append(line)
    out = "\n".join(kept).strip()
    if len(out) < 200:
        stats["too_short"] += 1; return None
    lines = [l for l in out.split("\n") if l]
    if lines and 1 - len(set(lines)) / len(lines) > 0.3:
        stats["repetitive"] += 1; return None
    return out


def run(src, dst):
    stats.clear(); bi = bo = 0
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
        for line in f:
            ex = json.loads(line); bi += len(ex["text"].encode()); stats["docs_in"] += 1
            t = clean_doc(ex["text"])
            if t:
                ex = {"source": ex["source"], "text": t}
                bo += len(t.encode()); stats["docs_out"] += 1
                g.write(json.dumps(ex, ensure_ascii=False) + "\n")
    res = {"file": src, **stats, "mb_in": round(bi / 1e6, 1), "mb_out": round(bo / 1e6, 1)}
    print(json.dumps(res, ensure_ascii=False))
    return res


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
