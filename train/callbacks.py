"""Trainer callbacks shared by CPT and SFT.

StopAfterHours   - stop cleanly (and save) before Kaggle's 12 h session limit. The decision
                   is broadcast from rank 0 so both DDP processes stop at the same step.
HubCheckpoint    - after every save, rank 0 uploads the checkpoint (weights + optimizer +
                   scheduler + RNG + trainer_state) to <repo>/last-checkpoint *synchronously*,
                   so a killed session never loses more than one save interval.
StepTimer        - logs seconds/step and tokens/s so budgets can be re-planned.
"""
import json, os, time

import torch
import torch.distributed as dist
from huggingface_hub import HfApi
from transformers import TrainerCallback


def _is_main():
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


class StopAfterHours(TrainerCallback):
    def __init__(self, hours):
        self.t0, self.limit = time.time(), hours * 3600

    def on_step_end(self, args, state, control, **kw):
        flag = torch.tensor([int(time.time() - self.t0 > self.limit)], device="cuda")
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(flag, 0)
        if flag.item():
            print(f"[StopAfterHours] time limit reached at step {state.global_step}; saving and stopping")
            control.should_save = True
            control.should_training_stop = True
        return control


class HubCheckpoint(TrainerCallback):
    def __init__(self, repo_id):
        self.repo_id, self.api = repo_id, HfApi()
        if _is_main():
            self.api.create_repo(repo_id, private=True, exist_ok=True)

    def on_save(self, args, state, control, **kw):
        if not state.is_world_process_zero:
            return
        ckpt = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if not os.path.isdir(ckpt):
            return
        t = time.time()
        self.api.upload_folder(repo_id=self.repo_id, folder_path=ckpt, path_in_repo="last-checkpoint",
                               delete_patterns=["*"], commit_message=f"checkpoint step {state.global_step}")
        with open(os.path.join(args.output_dir, "log_history.json"), "w") as f:
            json.dump(state.log_history, f)
        self.api.upload_file(repo_id=self.repo_id, path_or_fileobj=os.path.join(args.output_dir, "log_history.json"),
                             path_in_repo="log_history.json")
        print(f"[HubCheckpoint] pushed step {state.global_step} in {time.time()-t:.0f}s")


class StepTimer(TrainerCallback):
    """Measures wall-clock seconds per optimizer step (excluding save/eval steps) and writes
    {"step", "sec_per_step", "tokens_per_sec"} records into state.log_history every 10 steps."""
    def __init__(self, tokens_per_step, every=10):
        self.tps, self.every, self.t, self.buf = tokens_per_step, every, None, []

    def on_step_begin(self, args, state, control, **kw):
        self.t = time.time()

    def on_step_end(self, args, state, control, **kw):
        if self.t is not None:
            self.buf.append(time.time() - self.t)
        if len(self.buf) >= self.every or (state.global_step <= 5 and self.buf):
            dt = sorted(self.buf)[len(self.buf) // 2]
            rec = {"step": state.global_step, "sec_per_step": round(dt, 2)}
            if self.tps:
                rec["tokens_per_sec"] = round(self.tps / dt)
            if state.is_world_process_zero:
                state.log_history.append(rec); print("[StepTimer]", rec, flush=True)
            self.buf = []


def push_final(trainer, tok, repo_id, out_dir, extra_files=()):
    """Rank 0: save final weights in bf16 + tokenizer + log history and upload in one commit."""
    if not trainer.is_world_process_zero():
        return
    final = os.path.join(out_dir, "final")
    model = trainer.accelerator.unwrap_model(trainer.model)
    model.config.use_cache = True
    model.to(torch.bfloat16).save_pretrained(final)
    tok.save_pretrained(final)
    with open(os.path.join(final, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f)
    for p in extra_files:
        if os.path.exists(p):
            os.system(f"cp -r '{p}' '{final}/'")
    HfApi().upload_folder(repo_id=repo_id, folder_path=final, commit_message="final model")
    open(os.path.join(out_dir, "FINAL_DONE"), "w").write("ok\n")   # runner watchdog looks for this
    print(f"[push_final] uploaded final model to {repo_id}", flush=True)


def finish():
    """Leave cleanly: sync ranks, tear down NCCL, hard-exit (avoids the exit hang seen on Kaggle T4 x2)."""
    import sys
    try:
        if dist.is_available() and dist.is_initialized():
            dist.barrier(); dist.destroy_process_group()
    except Exception as e:
        print("finish:", e)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
