"""Supervised fine-tuning (full FT) on the bilingual prompt/completion dataset.

Identical hyper-parameters for both runs (controlled experiment Q2); only --base differs:
  torchrun --nproc_per_node=2 sft.py --base USER/qwen05b-cpt-main --data USER/sft-bilingual --hub_id USER/qwen05b-cpt-sft
  torchrun --nproc_per_node=2 sft.py --base Qwen/Qwen2.5-0.5B     --data USER/sft-bilingual --hub_id USER/qwen05b-sft-direct
"""
import argparse, os

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from callbacks import HubCheckpoint, StepTimer, StopAfterHours, finish, push_final

p = argparse.ArgumentParser()
p.add_argument("--base", required=True)
p.add_argument("--data", required=True)
p.add_argument("--hub_id", required=True)
p.add_argument("--epochs", type=float, default=2)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--micro_bs", type=int, default=8)
p.add_argument("--accum", type=int, default=4)
p.add_argument("--hours", type=float, default=11.0)
p.add_argument("--max_steps", type=int, default=-1)
p.add_argument("--no_liger", action="store_true")
p.add_argument("--resume", action="store_true")
p.add_argument("--check_masking", action="store_true")
a = p.parse_args()
OUT = "out"

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")   # same tokenizer + chat template for every run
tok.pad_token = "<|endoftext|>"
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32, attn_implementation="sdpa")
ds = load_dataset(a.data).select_columns(["prompt", "completion"])

cfg = SFTConfig(
    output_dir=OUT, run_name=a.hub_id.split("/")[-1], report_to="tensorboard",
    max_length=1024, packing=False, completion_only_loss=True,
    num_train_epochs=a.epochs, max_steps=a.max_steps, learning_rate=a.lr, lr_scheduler_type="cosine",
    warmup_steps=0.03, weight_decay=0.0, per_device_train_batch_size=a.micro_bs,
    gradient_accumulation_steps=a.accum, per_device_eval_batch_size=8, max_grad_norm=1.0,
    fp16=True, optim="adamw_bnb_8bit", disable_tqdm=True,
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    use_liger_kernel=not a.no_liger, logging_steps=10, train_sampling_strategy="group_by_length",
    eval_strategy="steps", eval_steps=200, save_strategy="steps", save_steps=300, save_total_limit=1,
    push_to_hub=False, ddp_find_unused_parameters=False, ddp_timeout=7200,
    dataset_num_proc=4, seed=42, data_seed=42,
)
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds["train"], eval_dataset=ds["validation"],
                     processing_class=tok,
                     callbacks=[StopAfterHours(a.hours), HubCheckpoint(a.hub_id), StepTimer(0)])

if a.check_masking and trainer.is_world_process_zero():
    batch = next(iter(trainer.get_train_dataloader()))
    for i in range(2):
        ids, lab = batch["input_ids"][i], batch["labels"][i]
        print("=== FULL INPUT ===\n", tok.decode(ids[ids != tok.pad_token_id]))
        print("=== TOKENS WITH LOSS ===\n", repr(tok.decode(ids[lab != -100])))

resume = f"{OUT}/last-checkpoint" if a.resume and os.path.isdir(f"{OUT}/last-checkpoint") else None
trainer.train(resume_from_checkpoint=resume)

if trainer.state.global_step >= trainer.state.max_steps:
    gc = trainer.accelerator.unwrap_model(trainer.model).generation_config
    gc.eos_token_id = [IM_END, tok.eos_token_id]; gc.pad_token_id = tok.pad_token_id
    gc.do_sample, gc.temperature, gc.top_p, gc.top_k = False, None, None, None
    push_final(trainer, tok, a.hub_id, OUT, extra_files=[f"{OUT}/runs"])
else:
    print(f"stopped at step {trainer.state.global_step}/{trainer.state.max_steps}: re-run with --resume")
finish()
