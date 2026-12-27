"""Build the CPT mixes by token budget, pack into 1024-token blocks, push to the Hub.

python tokenize_pack.py --user USER [--main_tokens 200e6 --abl_tokens 40e6]
Every mix is built from the start of the same shuffled Urdu train list, so the ablation
mixes share Urdu documents (controlled comparison). Languages are interleaved at the
document level (shuffle) before packing; documents are separated by <|endoftext|>.
"""
import argparse, json

import numpy as np
from datasets import Dataset, concatenate_datasets, load_dataset
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--user", required=True)
ap.add_argument("--main_tokens", type=float, default=200e6)
ap.add_argument("--abl_tokens", type=float, default=40e6)
ap.add_argument("--en_docs", type=int, default=150_000)
ap.add_argument("--num_proc", type=int, default=4)
a = ap.parse_args()

BLOCK = 1024
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
EOS = tok.convert_tokens_to_ids("<|endoftext|>")
HUB = f"{a.user}/cpt-packed"
NP = a.num_proc


def tokenize(ds):
    def f(b):
        ids = [x + [EOS] for x in tok(b["text"], add_special_tokens=False).input_ids]
        return {"input_ids": ids, "n": [len(x) for x in ids]}
    return ds.map(f, batched=True, num_proc=NP, remove_columns=ds.column_names)


def take_tokens(tds, budget):
    """Smallest prefix of documents whose token count reaches the budget."""
    cum = np.cumsum(np.asarray(tds["n"], dtype=np.int64))
    k = int(np.searchsorted(cum, budget)) + 1
    k = min(k, len(tds))
    if cum[k - 1] < budget:
        print(f"WARNING: only {cum[-1]/1e6:.1f}M tokens available for budget {budget/1e6:.1f}M")
    return tds.select(range(k)), int(cum[k - 1])


def pack(tds):
    def _pack(b):
        flat = [t for s in b["input_ids"] for t in s]
        n = len(flat) // BLOCK * BLOCK
        return {"input_ids": [flat[i:i + BLOCK] for i in range(0, n, BLOCK)]}
    return tds.select_columns(["input_ids"]).map(_pack, batched=True, batch_size=2000, num_proc=NP,
                                                 remove_columns=["input_ids"])


stats = {}
ur = load_dataset(f"{a.user}/urdu-corpus-clean")
ur_train = tokenize(ur["train"].shuffle(seed=0))
stats["urdu_train_tokens"] = int(np.sum(ur_train["n"]))
print("Urdu train tokens:", stats["urdu_train_tokens"] / 1e6, "M")

en_raw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
en_list = [x["text"] for _, x in zip(range(a.en_docs), en_raw)]
Dataset.from_dict({"text": en_list[:2000]}).push_to_hub(f"{a.user}/en-val-text", private=True)
en = tokenize(Dataset.from_dict({"text": en_list[2000:]}))
en_val = tokenize(Dataset.from_dict({"text": en_list[:2000]}))
stats["english_pool_tokens"] = int(np.sum(en["n"]))
print("English pool tokens:", stats["english_pool_tokens"] / 1e6, "M")


def build(name, urdu_frac, total):
    u, nu = take_tokens(ur_train, int(total * urdu_frac))
    parts, ne = [u], 0
    if urdu_frac < 1:
        e, ne = take_tokens(en, int(total * (1 - urdu_frac))); parts.append(e)
    mix = concatenate_datasets(parts).shuffle(seed=42)
    packed = pack(mix)
    stats[name] = {"urdu_tokens": nu, "english_tokens": ne, "urdu_share": round(nu / (nu + ne), 4),
                   "blocks": len(packed), "tokens": len(packed) * BLOCK}
    print(name, stats[name], flush=True)
    packed.push_to_hub(HUB, config_name=name, private=True)


for name, frac, total in [("u50", .5, a.abl_tokens), ("u70", .7, a.abl_tokens), ("u90", .9, a.abl_tokens),
                          ("u100", 1.0, a.abl_tokens), ("main", .75, a.main_tokens)]:
    build(name, frac, total)
pack(tokenize(ur["validation"])).push_to_hub(HUB, config_name="urdu_val", private=True)
pack(en_val).push_to_hub(HUB, config_name="en_val", private=True)
json.dump(stats, open("cpt_mix_stats.json", "w"), indent=2)
print(json.dumps(stats, indent=2))
