"""Deduplication: cross-document boilerplate lines, exact (SHA-1) and near-duplicate
(MinHash LSH, word 5-grams, Jaccard >= 0.8, 64 permutations).

python dedup.py in.jsonl out.jsonl [num_workers]
MinHash signatures are computed in parallel; LSH insertion/query is sequential.
"""
import collections, hashlib, json, sys
from multiprocessing import Pool

import numpy as np
from datasketch import LeanMinHash, MinHash, MinHashLSH

NUM_PERM, NGRAM, BOILER_MIN_DOCS = 64, 5, 50


def signature(text):
    w = text.split()
    shingles = {" ".join(w[i:i + NGRAM]).encode() for i in range(max(1, len(w) - NGRAM + 1))}
    m = MinHash(num_perm=NUM_PERM)
    m.update_batch(list(shingles))
    return LeanMinHash(m)   # built from the MinHash itself: works on datasketch 1.x and 2.x


def main(src, dst, workers=4):
    line_df = collections.Counter()
    for l in open(src, encoding="utf-8"):
        for ln in set(json.loads(l)["text"].split("\n")):
            if 0 < len(ln) < 100:
                line_df[ln] += 1
    boiler = {ln for ln, c in line_df.items() if c > BOILER_MIN_DOCS}
    del line_df

    st, seen = collections.Counter(), set()
    lsh = MinHashLSH(threshold=0.8, num_perm=NUM_PERM)
    st["boilerplate_line_types"] = len(boiler)

    def docs():
        for l in open(src, encoding="utf-8"):
            d = json.loads(l)
            d["text"] = "\n".join(x for x in d["text"].split("\n") if x not in boiler).strip()
            yield d

    def chunks(it, n=2000):
        buf = []
        for x in it:
            buf.append(x)
            if len(buf) == n:
                yield buf; buf = []
        if buf:
            yield buf

    bi = bo = 0
    with open(dst, "w", encoding="utf-8") as g, Pool(workers) as pool:
        i = 0
        for batch in chunks(docs()):
            sigs = pool.map(signature, [d["text"] for d in batch], chunksize=50)
            for d, hv in zip(batch, sigs):
                i += 1; st["docs_in"] += 1; bi += len(d["text"].encode())
                text = d["text"]
                if len(text) < 200:
                    st["short_after_boiler"] += 1; continue
                h = hashlib.sha1(" ".join(text.split()).encode()).digest()
                if h in seen:
                    st["exact_dup"] += 1; continue
                seen.add(h)
                m = hv
                if lsh.query(m):
                    st["near_dup"] += 1; continue
                lsh.insert(str(i), m)
                g.write(json.dumps(d, ensure_ascii=False) + "\n")
                st["kept"] += 1; bo += len(text.encode())
    res = {"file": src, **st, "mb_in": round(bi / 1e6, 1), "mb_out": round(bo / 1e6, 1)}
    print(json.dumps(res, ensure_ascii=False))
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
