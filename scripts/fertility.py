"""Tokenizer fertility of Qwen2.5 on Urdu vs English text."""
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")


def fertility(texts):
    w = sum(len(t.split()) for t in texts); b = sum(len(t.encode()) for t in texts)
    n = sum(len(x) for x in tok(list(texts), add_special_tokens=False).input_ids)
    return {"words": w, "bytes": b, "tokens": n, "tokens_per_word": round(n / w, 3),
            "bytes_per_token": round(b / n, 3), "chars_per_token": round(sum(map(len, texts)) / n, 3)}
