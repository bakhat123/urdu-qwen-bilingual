"""Perplexity + bits-per-byte on the held-out Urdu test split and English validation text.

python perplexity.py --user USER --out ppl.jsonl MODEL_ID [MODEL_ID ...]
Same tokenizer (Qwen2.5) for every model -> PPL is directly comparable; bpb is tokenizer-free.
Sliding window: block 1024, stride 512 (every token scored once, with >= 512 tokens of context).
"""
import argparse, json, math, time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="+")
ap.add_argument("--user", required=True)
ap.add_argument("--out", default="ppl.jsonl")
ap.add_argument("--n_docs", type=int, default=1000)
ap.add_argument("--max_tokens_per_doc", type=int, default=2048)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")


@torch.no_grad()
def ppl(m, texts, block=1024, stride=512):
    nll = n_tok = n_bytes = 0.0
    for t in texts:
        ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids[:, :a.max_tokens_per_doc].cuda()
        n_bytes += len(tok.decode(ids[0]).encode())
        prev = 0
        for s in range(0, ids.size(1), stride):
            e = min(s + block, ids.size(1)); x = ids[:, s:e]; y = x.clone()
            y[:, :-(e - prev)] = -100
            k = (y[:, 1:] != -100).sum().item()
            if k:
                loss = m(x, labels=y).loss.float().item(); nll += loss * k; n_tok += k
            prev = e
            if e == ids.size(1):
                break
    return math.exp(nll / n_tok), nll / math.log(2) / n_bytes


ur = load_dataset(f"{a.user}/urdu-corpus-clean", split="test")["text"][:a.n_docs]
en = load_dataset(f"{a.user}/en-val-text", split="train")["text"][:a.n_docs]
for mid in a.models:
    t = time.time()
    m = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float32, attn_implementation="sdpa").cuda().eval()
    pu, bu = ppl(m, ur); pe, be = ppl(m, en)
    r = {"model": mid, "urdu_ppl": round(pu, 3), "urdu_bpb": round(bu, 4), "english_ppl": round(pe, 3),
         "english_bpb": round(be, 4), "minutes": round((time.time() - t) / 60, 1)}
    print(json.dumps(r), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(r) + "\n")
    del m; torch.cuda.empty_cache()
