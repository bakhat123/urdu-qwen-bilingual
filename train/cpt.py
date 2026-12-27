"""Continual pre-training of Qwen2.5-0.5B on packed Urdu+English blocks (full fine-tuning).

Launch on Kaggle T4 x2:  torchrun --nproc_per_node=2 cpt.py --mix main --hub_id USER/qwen05b-cpt-main
Resume: download <hub_id>/last-checkpoint into out/last-checkpoint BEFORE torchrun and add --resume.
"""
import argparse, os

import torch
from datasets import load_dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
                          default_data_collator)

from callbacks import HubCheckpoint, StepTimer, StopAfterHours, finish, push_final

p = argparse.ArgumentParser()
p.add_argument("--mix", default="main")            # u50 / u70 / u90 / u100 / main
p.add_argument("--data", required=True)            # USER/cpt-packed
p.add_argument("--hub_id", required=True)          # USER/qwen05b-cpt-main
p.add_argument("--max_tokens", type=float, default=0)  # 0 = use the whole mix
p.add_argument("--lr", type=float, default=5e-5)
p.add_argument("--micro_bs", type=int, default=8)
p.add_argument("--accum", type=int, default=8)
p.add_argument("--hours", type=float, default=11.0)
p.add_argument("--max_steps", type=int, default=-1)
p.add_argument("--save_steps", type=int, default=150)
p.add_argument("--eval_steps", type=int, default=100)
p.add_argument("--no_liger", action="store_true")
p.add_argument("--resume", action="store_true")
a = p.parse_args()

BLOCK, OUT = 1024, "out"
world = int(os.environ.get("WORLD_SIZE", 1))
tokens_per_step = a.micro_bs * a.accum * world * BLOCK

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32,
                                             attn_implementation="sdpa")

add_labels = lambda b: {"labels": b["input_ids"]}
train = load_dataset(a.data, a.mix, split="train")
if a.max_tokens:
    train = train.select(range(min(len(train), int(a.max_tokens // BLOCK))))
train = train.map(add_labels, batched=True)
evals = {"urdu": load_dataset(a.data, "urdu_val", split="train").select(range(200)).map(add_labels, batched=True),
         "english": load_dataset(a.data, "en_val", split="train").select(range(200)).map(add_labels, batched=True)}
print(f"train blocks {len(train)} = {len(train)*BLOCK/1e6:.1f}M tokens; tokens/step {tokens_per_step}; "
      f"steps {len(train)*BLOCK//tokens_per_step}")

args = TrainingArguments(
    output_dir=OUT, run_name=a.hub_id.split("/")[-1], report_to="tensorboard",
    per_device_train_batch_size=a.micro_bs, per_device_eval_batch_size=8, gradient_accumulation_steps=a.accum,
    learning_rate=a.lr, lr_scheduler_type="cosine_with_min_lr", lr_scheduler_kwargs={"min_lr_rate": 0.1},
    warmup_steps=0.02, weight_decay=0.1, adam_beta1=0.9, adam_beta2=0.95, max_grad_norm=1.0,
    num_train_epochs=1, max_steps=a.max_steps,
    fp16=True, optim="adamw_bnb_8bit", disable_tqdm=True,
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    use_liger_kernel=not a.no_liger,
    logging_steps=10, eval_strategy="steps", eval_steps=a.eval_steps, eval_on_start=True,
    save_strategy="steps", save_steps=a.save_steps, save_total_limit=1,
    push_to_hub=False, ddp_find_unused_parameters=False, ddp_timeout=7200,
    dataloader_num_workers=2, seed=42, data_seed=42,
)
trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=evals,
                  data_collator=default_data_collator,
                  callbacks=[StopAfterHours(a.hours), HubCheckpoint(a.hub_id), StepTimer(tokens_per_step)])
resume = f"{OUT}/last-checkpoint" if a.resume and os.path.isdir(f"{OUT}/last-checkpoint") else None
print("resume from:", resume)
trainer.train(resume_from_checkpoint=resume)

if trainer.state.global_step >= trainer.state.max_steps:
    push_final(trainer, tok, a.hub_id, OUT, extra_files=[f"{OUT}/runs"])
else:
    print(f"stopped at step {trainer.state.global_step}/{trainer.state.max_steps}: re-run with --resume")
finish()
