"""Gradio demo: bilingual Urdu–English assistant (CPU is enough for 0.5B).

python demo/app.py            (HF login needed while the model repos are private)
A dropdown switches between Base / Instruct / SFT-direct / CPT→SFT to show the difference live.
"""
import os
from threading import Thread

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

USER = os.environ.get("HF_USER", "bakhat125")
MODELS = {"CPT → SFT (ours)": f"{USER}/qwen05b-cpt-sft", "SFT-direct (ours)": f"{USER}/qwen05b-sft-direct",
          "Qwen2.5-0.5B-Instruct": "Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B (base)": "Qwen/Qwen2.5-0.5B"}
SYSTEM = "You are a helpful bilingual Urdu–English assistant. Reply in the language of the user's request."
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
_cache = {}


def get_model(label):
    if label not in _cache:
        _cache.clear()   # keep one model in RAM
        _cache[label] = AutoModelForCausalLM.from_pretrained(MODELS[label], dtype=torch.float32).eval()
    return _cache[label]


def chat(message, history, model_label, temperature, max_new_tokens):
    model = get_model(model_label)
    msgs = [{"role": "system", "content": SYSTEM}] + \
           [{"role": h["role"], "content": h["content"]} for h in history if isinstance(h.get("content"), str)] + \
           [{"role": "user", "content": message}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kw = dict(**ids, streamer=streamer, max_new_tokens=int(max_new_tokens), repetition_penalty=1.1,
              eos_token_id=[IM_END, tok.eos_token_id], pad_token_id=tok.eos_token_id)
    kw.update(dict(do_sample=True, temperature=temperature, top_p=0.9) if temperature > 0 else dict(do_sample=False))
    Thread(target=model.generate, kwargs=kw).start()
    out = ""
    for piece in streamer:
        out += piece
        yield out


CSS = ".message, .message-content, textarea { unicode-bidi: plaintext; text-align: start; }"   # Urdu RTL
demo = gr.ChatInterface(
    chat,
    title="Urdu–English Assistant (Qwen2.5-0.5B, CPT + SFT)",
    additional_inputs=[gr.Dropdown(list(MODELS), value=list(MODELS)[0], label="Model"),
                       gr.Slider(0, 1.2, 0.3, label="Temperature"),
                       gr.Slider(64, 512, 256, step=32, label="Max new tokens")],
    examples=[["آپ کون ہیں؟"], ["Who are you?"],
              ["درج ذیل جملے کا انگریزی میں ترجمہ کریں: آج موسم بہت خوشگوار ہے۔"],
              ["Translate into Urdu: Knowledge is power."],
              ["Summarize the benefits of exercise in three points."], ["What is the capital of France?"]])

if __name__ == "__main__":
    demo.launch(css=CSS)   # Gradio 6: css is a launch() argument; messages format is the default
