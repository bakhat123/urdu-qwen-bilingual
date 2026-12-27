"""Greedy answers to the 60 eval prompts for each model (batched, left padding).

python generate_answers.py --prompts prompts/eval_prompts.jsonl --outdir answers MODEL_ID [...]
Every model gets the same bilingual system prompt and the Qwen ChatML template.
"""
import argparse, json, os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = "You are a helpful bilingual Urdu–English assistant. Reply in the language of the user's request."
ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="+")
ap.add_argument("--prompts", default="prompts/eval_prompts.jsonl")
ap.add_argument("--outdir", default="answers")
ap.add_argument("--bs", type=int, default=10)
ap.add_argument("--max_new_tokens", type=int, default=400)
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", padding_side="left")
tok.pad_token = "<|endoftext|>"
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
prompts = [json.loads(l) for l in open(a.prompts, encoding="utf-8")]
texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p["prompt"]}],
                                 tokenize=False, add_generation_prompt=True) for p in prompts]

for mid in a.models:
    m = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float32, attn_implementation="sdpa").cuda().eval()
    name = mid.split("/")[-1]
    with open(f"{a.outdir}/answers_{name}.jsonl", "w", encoding="utf-8") as g:
        for i in range(0, len(texts), a.bs):
            enc = tok(texts[i:i + a.bs], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                out = m.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, repetition_penalty=1.1,
                                 eos_token_id=[IM_END, tok.eos_token_id], pad_token_id=tok.pad_token_id,
                                 temperature=None, top_p=None, top_k=None)
            for ex, o in zip(prompts[i:i + a.bs], out):
                resp = tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True).strip()
                g.write(json.dumps({**ex, "model": mid, "response": resp}, ensure_ascii=False) + "\n")
    print("done", mid, flush=True)
    del m; torch.cuda.empty_cache()
