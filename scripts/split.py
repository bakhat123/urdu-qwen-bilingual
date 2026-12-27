"""Split by document, seed 42: 1 % validation, 1 % test (min 1000 docs each), rest train."""
import json, random, sys


def main(src, outdir="."):
    random.seed(42)
    docs = [json.loads(l) for l in open(src, encoding="utf-8")]
    random.shuffle(docs)
    n = len(docs); k = max(1000, n // 100)
    parts = {"validation": docs[:k], "test": docs[k:2 * k], "train": docs[2 * k:]}
    for name, part in parts.items():
        with open(f"{outdir}/urdu_{name}.jsonl", "w", encoding="utf-8") as f:
            for d in part:
                f.write(json.dumps({"text": d["text"], "source": d["source"]}, ensure_ascii=False) + "\n")
        print(name, len(part))
    return {k: len(v) for k, v in parts.items()}


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ".")
