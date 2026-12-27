"""Phase 1 (Kaggle CPU notebook N1): download -> clean -> dedup -> split -> stats -> push.

python build_corpus.py --user USER [--fineweb_docs 600000]
Sources (3 sources, 3 genres):
  wikipedia_ur  encyclopedia  wikimedia/wikipedia 20231101.ur          CC BY-SA 3.0
  voa_urdu      news          own scraping of urduvoa.com (USER/urdu-scraped-voa, private)  public domain
  fineweb2_ur   web           HuggingFaceFW/fineweb-2 urd_Arab                ODC-By
Writes corpus_stats.json (every number used in DATA_CARD.md) and pushes
USER/urdu-corpus-clean (private, splits train/validation/test).
"""
import argparse, collections, json, os, time

import regex
from datasets import load_dataset
from tqdm.auto import tqdm

import clean_filter, dedup, split

ap = argparse.ArgumentParser()
ap.add_argument("--user", required=True)
ap.add_argument("--fineweb_docs", type=int, default=600_000)
ap.add_argument("--workers", type=int, default=4)
a = ap.parse_args()
os.makedirs("raw", exist_ok=True); os.makedirs("clean", exist_ok=True)
stats = {"sources": {}}
t0 = time.time()


def dump(ds, name, max_docs=None, text_key="text"):
    n, path = 0, f"raw/{name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for ex in tqdm(ds, desc=name, mininterval=60):
            t = ex[text_key]
            if t and t.strip():
                f.write(json.dumps({"source": name, "text": t}, ensure_ascii=False) + "\n"); n += 1
                if max_docs and n >= max_docs:
                    break
    mb = os.path.getsize(path) / 1e6
    print(name, n, f"{mb:.0f} MB", flush=True)
    return path


raw = {
    "wikipedia_ur": dump(load_dataset("wikimedia/wikipedia", "20231101.ur", split="train", streaming=True), "wikipedia_ur"),
    "fineweb2_ur": dump(load_dataset("HuggingFaceFW/fineweb-2", name="urd_Arab", split="train", streaming=True),
                        "fineweb2_ur", max_docs=a.fineweb_docs),
}
print(f"download done {time.time()-t0:.0f}s", flush=True)

# 1) clean each source
for name, path in raw.items():
    stats["sources"][name] = {"clean": clean_filter.run(path, f"clean/{name}.jsonl")}
    os.remove(path)

# 1b) own scraping: the PC uploads USER/urdu-scraped-voa and then a COMPLETE marker; wait for it (max 8 h)
from huggingface_hub import HfApi
api = HfApi()
for _ in range(96):
    try:
        if "COMPLETE" in api.list_repo_files(f"{a.user}/urdu-scraped-voa", repo_type="dataset"):
            break
    except Exception as e:
        print("waiting for scraped data:", str(e)[:80], flush=True)
    time.sleep(300)
raw["voa_urdu"] = dump(load_dataset(f"{a.user}/urdu-scraped-voa", split="train"), "voa_urdu")
stats["sources"]["voa_urdu"] = {"raw_mb": round(os.path.getsize(raw["voa_urdu"]) / 1e6, 1),
                                "clean": clean_filter.run(raw["voa_urdu"], "clean/voa_urdu.jsonl")}
os.remove(raw["voa_urdu"])

# 2) per-source dedup (boilerplate lines + exact + near-dup), then one cross-source pass
for name in raw:
    stats["sources"][name]["dedup"] = dedup.main(f"clean/{name}.jsonl", f"clean/{name}.dedup.jsonl", a.workers)
with open("clean/all.jsonl", "w", encoding="utf-8") as g:
    for name in ["wikipedia_ur", "voa_urdu", "fineweb2_ur"]:      # earlier sources win ties
        for l in open(f"clean/{name}.dedup.jsonl", encoding="utf-8"):
            g.write(l)
stats["cross_source_dedup"] = dedup.main("clean/all.jsonl", "clean/final.jsonl", a.workers)
print(f"dedup done {time.time()-t0:.0f}s", flush=True)

# 3) totals per source on the final corpus
AR = regex.compile(r"\p{Script=Arabic}+")
per = collections.defaultdict(lambda: {"docs": 0, "mb": 0.0, "words": 0})
vocab = collections.Counter()
for l in open("clean/final.jsonl", encoding="utf-8"):
    d = json.loads(l); s = per[d["source"]]
    s["docs"] += 1; s["mb"] += len(d["text"].encode()) / 1e6; w = d["text"].split(); s["words"] += len(w)
    vocab.update(AR.findall(d["text"]))
stats["final"] = {k: {**v, "mb": round(v["mb"], 1)} for k, v in per.items()}
stats["total"] = {"docs": sum(v["docs"] for v in per.values()), "mb": round(sum(v["mb"] for v in per.values()), 1),
                  "words": sum(v["words"] for v in per.values()), "unique_urdu_words": len(vocab)}
stats["top_words"] = vocab.most_common(30)
del vocab

# 4) split + push
stats["splits"] = split.main("clean/final.jsonl", ".")
ds = load_dataset("json", data_files={s: f"urdu_{s}.jsonl" for s in ["train", "validation", "test"]})
ds.push_to_hub(f"{a.user}/urdu-corpus-clean", private=True)

# 5) tokenizer fertility (Urdu validation vs English FineWeb-Edu sample)
from fertility import fertility
stats["fertility"] = {"urdu": fertility(ds["validation"]["text"][:3000])}
en = [x["text"] for _, x in zip(range(3000), load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT",
                                                          split="train", streaming=True))]
stats["fertility"]["english"] = fertility(en)
bpt = stats["fertility"]["urdu"]["bytes_per_token"]
stats["total"]["est_qwen_tokens_M"] = round(stats["total"]["mb"] / bpt, 1)
stats["elapsed_min"] = round((time.time() - t0) / 60, 1)
json.dump(stats, open("corpus_stats.json", "w"), indent=2, ensure_ascii=False)
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj="corpus_stats.json", path_in_repo="corpus_stats.json",
                    repo_id=f"{a.user}/urdu-corpus-clean", repo_type="dataset")
print(json.dumps(stats, indent=2, ensure_ascii=False))
