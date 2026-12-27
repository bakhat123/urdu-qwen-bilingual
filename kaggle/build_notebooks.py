"""Generate the Kaggle notebooks N0-N6 (notebooks/*.ipynb) and their kernel folders (kaggle/kernels/*).

python kaggle/build_notebooks.py            # reads config.json
Every notebook is self-contained: project scripts are embedded with %%writefile, so a notebook can be
re-run on Kaggle (or Colab) without cloning a repository. Push with:
    kaggle kernels push -p kaggle/kernels/<slug> [--accelerator NvidiaTeslaT4]
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "config.json")))
import sys
ACCOUNT = sys.argv[1] if len(sys.argv) > 1 else "a"          # "a" = main account, "b" = teammate account
U = CFG["hf_user"]                                           # all accounts push to the same HF user
KU = CFG["kaggle_user"] if ACCOUNT == "a" else CFG["kaggle_user_b"]
KDIR = "kernels" if ACCOUNT == "a" else "kernels_b"
PIP = CFG["pip"]


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def embed(*paths):
    cells = []
    for p in paths:
        txt = open(os.path.join(ROOT, p), encoding="utf-8").read()
        cells.append(code(f"%%writefile {os.path.basename(p)}\n{txt}"))
    return cells


SETUP = f'''
import os, subprocess, sys, time
T_START = time.time()
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    import glob
    tf = glob.glob("/kaggle/input/**/hf-token-private*/token", recursive=True) + glob.glob("/kaggle/input/**/token", recursive=True)
    if tf:
        os.environ["HF_TOKEN"] = open(tf[0]).read().strip()          # private Kaggle dataset
    else:
        try:
            from google.colab import userdata; os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
        except Exception:
            print("WARNING: no HF token found (Kaggle secret / private dataset / Colab secret)")
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
HF_USER = "{U}"
'''
PIP_CELL = f"!pip -q install -U {PIP}\n!pip freeze | grep -iE '^(torch|transformers|trl|datasets|accelerate|peft|bitsandbytes|liger|huggingface)' \n!nvidia-smi -L || true"


def notebook(cells):
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


NB = {}

# ---------------------------------------------------------------- N0: environment + throughput probe (GPU)
NB["N0_env_check"] = ("urdu-qwen-n0-env-check", True, [
    md("# N0 — environment check + throughput probe (T4 x2)\nChecks the secret, library versions, fp16 + SDPA + "
       "Liger + 8-bit AdamW + DDP on Qwen2.5-0.5B, and measures seconds/step on random 1024-token blocks."),
    code(SETUP), code(PIP_CELL),
    *embed("train/callbacks.py"),
    code('''%%writefile probe.py
import os, time, torch, json, argparse
from datasets import Dataset
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, default_data_collator
from callbacks import StepTimer, HubCheckpoint, StopAfterHours
p = argparse.ArgumentParser(); p.add_argument("--micro_bs", type=int, default=4); p.add_argument("--accum", type=int, default=16)
p.add_argument("--steps", type=int, default=20); p.add_argument("--hub_id", default=""); p.add_argument("--resume", action="store_true")
p.add_argument("--no_liger", action="store_true"); p.add_argument("--no_ckpt", action="store_true"); a = p.parse_args()
torch.manual_seed(0)
ids = torch.randint(0, 150000, (6144, 1024)).tolist()
ds = Dataset.from_dict({"input_ids": ids, "labels": ids})
m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32, attn_implementation="sdpa")
world = int(os.environ.get("WORLD_SIZE", 1))
args = TrainingArguments(output_dir="probe_out", per_device_train_batch_size=a.micro_bs, gradient_accumulation_steps=a.accum,
    max_steps=a.steps, learning_rate=5e-5, fp16=True, optim="adamw_bnb_8bit", gradient_checkpointing=not a.no_ckpt,
    gradient_checkpointing_kwargs={"use_reentrant": False}, use_liger_kernel=not a.no_liger, logging_steps=1,
    report_to="none", save_strategy="steps" if a.hub_id else "no", save_steps=10, save_total_limit=1,
    ddp_find_unused_parameters=False, ddp_timeout=7200, dataloader_num_workers=2)
cbs = [StepTimer(a.micro_bs * a.accum * world * 1024, every=2), StopAfterHours(5)]
if a.hub_id: cbs.append(HubCheckpoint(a.hub_id))
tr = Trainer(model=m, args=args, train_dataset=ds, data_collator=default_data_collator, callbacks=cbs)
t0 = time.time()
tr.train(resume_from_checkpoint="probe_out/last-checkpoint" if a.resume else None)
if tr.is_world_process_zero():
    logs = [l for l in tr.state.log_history if "sec_per_step" in l]
    sps = sorted(l["sec_per_step"] for l in logs[1:]) or [0]
    print("PROBE_RESULT", json.dumps({"micro_bs": a.micro_bs, "accum": a.accum, "liger": not a.no_liger, "world": world,
          "resumed": a.resume, "final_step": tr.state.global_step, "median_sec_per_step": sps[len(sps)//2],
          "tokens_per_sec": round(a.micro_bs * a.accum * world * 1024 / sps[len(sps)//2]) if sps[0] else None,
          
          "ckpt": not a.no_ckpt, "max_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2), "wall_s": round(time.time() - t0)}))
'''),
    code('''from huggingface_hub import snapshot_download, whoami, HfApi
print("HF user:", whoami()["name"])
snapshot_download("Qwen/Qwen2.5-0.5B")
SMOKE = f"{HF_USER}/qwen05b-smoke-test"
try: HfApi().delete_repo(SMOKE)
except Exception: pass'''),
    md("## 1) 20 steps at the real CPT batch (micro 4 × accum 16 × 2 GPUs = 131k tokens/step), checkpoint pushed to the Hub at step 10 and 20"),
    code("!torchrun --nproc_per_node=2 probe.py --micro_bs 4 --accum 16 --steps 20 --hub_id {SMOKE} 2>&1 | grep -vE 'it/s]|s/it]' | tail -45"),
    md("## 2) Resume test: wipe local disk, download `last-checkpoint` from the Hub, continue to step 24"),
    code('''!rm -rf probe_out
snapshot_download(SMOKE, allow_patterns="last-checkpoint/*", local_dir="probe_out")
print(sorted(os.listdir("probe_out/last-checkpoint")))'''),
    code("!torchrun --nproc_per_node=2 probe.py --micro_bs 4 --accum 16 --steps 24 --resume 2>&1 | grep -vE 'it/s]|s/it]' | grep -E 'PROBE_RESULT|Error|error' | tail -10"),
    md("## 3) Larger micro-batch (8 × accum 8) for speed comparison"),
    code("!torchrun --nproc_per_node=2 probe.py --micro_bs 8 --accum 8 --steps 8 2>&1 | grep -vE 'it/s]|s/it]' | grep -E 'PROBE_RESULT|Error|error|OutOfMemory' | tail -10"),
    code('''HfApi().delete_repo(SMOKE); print("smoke-test repo deleted")'''),
])

_n0 = NB["N0_env_check"][2]
_probe_cells = [c for c in _n0 if "".join(c["source"]).startswith("%%writefile probe.py")]
SPEED = [("--micro_bs 8 --accum 8", "ckpt, micro 8"), ("--micro_bs 16 --accum 4", "ckpt, micro 16"),
         ("--micro_bs 4 --accum 16 --no_ckpt", "no ckpt, micro 4"), ("--micro_bs 8 --accum 8 --no_ckpt", "no ckpt, micro 8"),
         ("--micro_bs 8 --accum 8 --no_liger", "ckpt, micro 8, no Liger")]
NB["N0b_speed"] = ("urdu-qwen-n0b-speed", True, [
    md("# N0b — throughput sweep (T4 x2): micro-batch, gradient checkpointing, Liger. 6 steps each."),
    code(SETUP), code(PIP_CELL), *embed("train/callbacks.py"), *_probe_cells,
    code('from huggingface_hub import snapshot_download\nsnapshot_download("Qwen/Qwen2.5-0.5B")'),
    *[code(f"!torchrun --nproc_per_node=2 probe.py {args} --steps 6 2>&1 | grep -E 'PROBE_RESULT|StepTimer|OutOfMemory|Error' | tail -6  # {label}")
      for args, label in SPEED],
])

# ---------------------------------------------------------------- N1: Urdu corpus (CPU)
NB["N1_data_urdu"] = ("urdu-qwen-n1-data-urdu", False, [
    md("# N1 — build the clean Urdu corpus (CPU)\nWikipedia (ur) + own VOA Urdu scrape + FineWeb-2 urd_Arab → "
       "normalize → clean/filter → dedup (exact + MinHash LSH) → split 98/1/1 → push `urdu-corpus-clean` (private)."),
    code(SETUP), code(f"!pip -q install -U {CFG['pip_cpu']}"),
    *embed("scripts/normalize.py", "scripts/clean_filter.py", "scripts/dedup.py", "scripts/split.py",
           "scripts/fertility.py", "scripts/build_corpus.py"),
    code(f"!python build_corpus.py --user {U} --fineweb_docs {CFG['fineweb_docs']} --workers 4"),
])

# ---------------------------------------------------------------- N2: mixes + tokenize (CPU)
NB["N2_mix_tokenize"] = ("urdu-qwen-n2-mix-tokenize", False, [
    md("# N2 — English replay, CPT mixes by token budget, pack to 1024, push `cpt-packed` (CPU)"),
    code(SETUP), code(f"!pip -q install -U {CFG['pip_cpu']}"),
    *embed("scripts/tokenize_pack.py"),
    code(f"!python tokenize_pack.py --user {U} --main_tokens {CFG['main_tokens']} --abl_tokens {CFG['abl_tokens']} --num_proc 4"),
    code(f'''from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj="cpt_mix_stats.json", path_in_repo="cpt_mix_stats.json", repo_id="{U}/cpt-packed", repo_type="dataset")'''),
])

# ---------------------------------------------------------------- N3: CPT (GPU), runs a list of jobs, resumable
RUNNER = '''
import json, os, subprocess, time
from huggingface_hub import HfApi, snapshot_download
api = HfApi()
SESSION_HOURS = 11.3          # stop every job before Kaggle's 12 h limit

def repo_files(repo):
    try: return api.list_repo_files(repo)
    except Exception: return []

def run_job(script, hub_id, extra):
    files = repo_files(hub_id)
    if "model.safetensors" in files and "log_history.json" in files and not any(f.startswith("last-checkpoint/") for f in files):
        print("already finished:", hub_id); return True
    if os.path.exists("out"): subprocess.run(["rm", "-rf", "out"])
    resume = ""
    if any(f.startswith("last-checkpoint/") for f in files):
        snapshot_download(hub_id, allow_patterns="last-checkpoint/*", local_dir="out"); resume = "--resume"
        print("resuming", hub_id)
    hours = SESSION_HOURS - (time.time() - T_START) / 3600 - 0.25
    if hours < 0.5:
        print("not enough session time left for", hub_id); return False
    cmd = f"HF_DATASETS_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1 torchrun --nproc_per_node=2 {script} --hub_id {hub_id} {extra} --hours {hours:.2f} {resume}"
    print(">>>", cmd, flush=True)
    proc = subprocess.Popen(cmd + " 2>&1 | grep --line-buffered -vE 'it/s]|s/it]'", shell=True, start_new_session=True)
    done_at = None
    while proc.poll() is None:            # watchdog: kill a run that hangs after its final upload
        time.sleep(20)
        if os.path.exists("out/FINAL_DONE"):
            done_at = done_at or time.time()
            if time.time() - done_at > 180:
                print("watchdog: final model uploaded but process still alive; killing it", flush=True)
                os.killpg(proc.pid, 9); break
    proc.wait()
    # finished runs upload out/final; remove the optimizer checkpoint so the repo is clean
    if os.path.isdir("out/final"):
        try: api.delete_folder("last-checkpoint", repo_id=hub_id, commit_message="training finished: drop optimizer state")
        except Exception as e: print("cleanup:", e)
        return True
    return False
'''

def cpt_nb(slug, title, jobs):
    calls = "\n".join(f'ok = run_job("cpt.py", "{U}/qwen05b-cpt-{name}", "--mix {name} --data {U}/cpt-packed {extra}") and ok'
                      for name, extra in jobs)
    return (slug, True, [
        md(f"# N3 — {title}\nFull-parameter CPT of Qwen2.5-0.5B on T4 x2 (fp16 AMP, fp32 weights, SDPA, Liger, "
           "8-bit AdamW, seq 1024, global batch 128×1024). Resumable: checkpoints go to `<repo>/last-checkpoint`; "
           "re-running the notebook continues where it stopped."),
        code(SETUP), code(PIP_CELL),
        *embed("train/callbacks.py", "train/cpt.py"),
        code(f'''from huggingface_hub import snapshot_download
from datasets import load_dataset
snapshot_download("Qwen/Qwen2.5-0.5B")
for c in {[n for n, _ in jobs] + ["urdu_val", "en_val"]}: load_dataset("{U}/cpt-packed", c)'''),
        code(RUNNER),
        code("ok = True\n" + calls + "\nprint('ALL JOBS FINISHED' if ok else 'SOME JOBS NEED ANOTHER SESSION')"),
    ])


abl = CFG["abl_run_tokens"]
NB["N3_cpt_ablations"] = cpt_nb("urdu-qwen-n3-cpt-ablations", "CPT ablations u50 / u70 / u90 (Q1)",
                                [(m, f"--max_tokens {abl}") for m in CFG["ablations"]])
NB["N3_cpt_main"] = cpt_nb("urdu-qwen-n3-cpt-main", "CPT main run (75 % Urdu / 25 % English replay)",
                           [("main", f"--max_tokens {CFG['main_run_tokens']}")])
NB["N3_cpt_debug"] = cpt_nb("urdu-qwen-n3-cpt-debug", "CPT 20-step debug run",
                            [("u50", "--max_steps 20 --save_steps 10 --eval_steps 10")])
NB["N3_cpt_debug"][2][-1] = code(f'ok = run_job("cpt.py", "{U}/qwen05b-cpt-debug", "--mix u50 --data {U}/cpt-packed --max_steps 20 --save_steps 10 --eval_steps 10")')

# ---------------------------------------------------------------- N4: SFT data (CPU)
NB["N4_sft_data"] = ("urdu-qwen-n4-sft-data", False, [
    md("# N4 — build the bilingual SFT dataset, push `sft-bilingual` (CPU)"),
    code(SETUP), code(f"!pip -q install -U {CFG['pip_cpu']}"),
    *embed("scripts/normalize.py", "scripts/build_sft.py", "eval/prompts/eval_prompts.jsonl"),
    code(f"!python build_sft.py --user {U} --eval_prompts eval_prompts.jsonl --codemixed {U}/sft-codemixed-none"),
])

# ---------------------------------------------------------------- N5: SFT (GPU)
def sft_nb(slug, title, jobs, extra=""):
    calls = "\n".join(f'ok = run_job("sft.py", "{U}/{hub}", "--base {base} --data {U}/sft-bilingual {extra}") and ok'
                      for hub, base in jobs)
    return (slug, True, [
        md(f"# N5 — {title}\nIdentical SFT recipe for both runs (Q2): full FT, fp16 AMP, 2 epochs, LR 2e-5 cosine, "
           "global batch 64, max length 1024, loss on the assistant answer only (incl. `<|im_end|>`)."),
        code(SETUP), code(PIP_CELL),
        *embed("train/callbacks.py", "train/sft.py"),
        code(f'''from huggingface_hub import snapshot_download
from datasets import load_dataset
for m in {sorted({b for _, b in jobs})}: snapshot_download(m)
snapshot_download("Qwen/Qwen2.5-0.5B"); load_dataset("{U}/sft-bilingual")'''),
        code(RUNNER),
        code("ok = True\n" + calls + "\nprint('ALL JOBS FINISHED' if ok else 'SOME JOBS NEED ANOTHER SESSION')"),
    ])


NB["N5_sft_direct"] = sft_nb("urdu-qwen-n5-sft-direct", "SFT-direct (base Qwen2.5-0.5B → SFT)",
                             [("qwen05b-sft-direct", "Qwen/Qwen2.5-0.5B")])
NB["N5_cpt_sft"] = sft_nb("urdu-qwen-n5-cpt-sft", "CPT→SFT (qwen05b-cpt-main → SFT)",
                          [("qwen05b-cpt-sft", f"{U}/qwen05b-cpt-main")])
NB["N5_sft_debug"] = sft_nb("urdu-qwen-n5-sft-debug", "SFT 20-step debug + masking check",
                            [("qwen05b-sft-debug", "Qwen/Qwen2.5-0.5B")], extra="--max_steps 20 --check_masking")

# ---------------------------------------------------------------- N6: evaluation (GPU)
BASELINES = ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"]
ABL = [f"{U}/qwen05b-cpt-{m}" for m in CFG["ablations"]]
EVAL_MODELS = BASELINES + ABL + [f"{U}/qwen05b-cpt-main", f"{U}/qwen05b-sft-direct", f"{U}/qwen05b-cpt-sft"]
GEN_MODELS = BASELINES + [f"{U}/qwen05b-sft-direct", f"{U}/qwen05b-cpt-sft"]
LM_TASKS = CFG["lm_eval_tasks"]


def eval_nb(slug, tag, title, ppl_models, gen_models, lm_models=None):
    lm_models = ppl_models if lm_models is None else lm_models
    dl = sorted(set(ppl_models + gen_models + lm_models), key=(ppl_models + gen_models + lm_models).index)
    """Perplexity on GPU 0; answers then lm-eval on GPU 1. Outputs are suffixed with `tag` so phases never overwrite."""
    return (slug, True, [
        md(f"# N6{tag} — evaluation: {title}\nT4 x2: GPU 0 = perplexity, GPU 1 = answers + lm-eval; results are pushed to `{U}/eval-results`."),
        code(SETUP), code(PIP_CELL + "\n!pip -q install 'lm-eval>=0.4' sacrebleu"),
        *embed("eval/perplexity.py", "eval/generate_answers.py", "eval/lm_eval_summary.py", "eval/prompts/eval_prompts.jsonl"),
        code(f'''from huggingface_hub import snapshot_download
for m in {dl}: snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"], ignore_patterns=["last-checkpoint/*", "runs/*"])'''),
        code(f'''import subprocess, os
models, gen, lms = {ppl_models}, {gen_models}, {lm_models}
def lm(ms):   # batch 4: fp32 logits over a 151k vocabulary are ~0.6 GB per 1k-token sequence
    return " ; ".join(f"lm_eval --model hf --model_args pretrained={{m}},dtype=float32 --tasks {LM_TASKS} --batch_size 4 "
                      f"--limit {CFG['lm_eval_limit']} --output_path lm_eval/{{m.split('/')[-1]}} >> lm_eval_{tag}.log 2>&1" for m in ms)
# GPU 0: perplexity, then the second half of lm-eval; GPU 1: answers, then the first half of lm-eval
h = (len(lms) + 1) // 2
c0 = " ; ".join(x for x in [f"python perplexity.py --user {U} --out ppl_{tag}.jsonl " + " ".join(models) + " > ppl_{tag}.log 2>&1" if models else "", lm(lms[h:])] if x)
c1 = " ; ".join(x for x in [f"python generate_answers.py --prompts eval_prompts.jsonl --outdir answers " + " ".join(gen) + " > gen_{tag}.log 2>&1" if gen else "", lm(lms[:h])] if x)
procs = [subprocess.Popen(f"export CUDA_VISIBLE_DEVICES={{i}}; " + c, shell=True) for i, c in enumerate([c0, c1]) if c]
for pr in procs: pr.wait()
for f in ["ppl_{tag}.log", "gen_{tag}.log", "lm_eval_{tag}.log"]:
    if os.path.exists(f): print("=====", f); print(open(f).read()[-3000:])'''),
        code(f'''!python lm_eval_summary.py lm_eval && mv lm_eval_summary.json lm_eval_summary_{tag}.json
from huggingface_hub import HfApi
api = HfApi(); api.create_repo("{U}/eval-results", repo_type="dataset", private=True, exist_ok=True)
for p in ["ppl_{tag}.jsonl", "lm_eval_summary_{tag}.json", "ppl_{tag}.log", "gen_{tag}.log", "lm_eval_{tag}.log"]:
    if os.path.exists(p): api.upload_file(path_or_fileobj=p, path_in_repo=p, repo_id="{U}/eval-results", repo_type="dataset")
for d in ["answers", "lm_eval"]:
    if os.path.isdir(d): api.upload_folder(folder_path=d, path_in_repo=d, repo_id="{U}/eval-results", repo_type="dataset")
print("EVAL {tag} DONE")'''),
    ])


NB["N6a_eval_pre"] = eval_nb("urdu-qwen-n6a-eval-pre", "a", "baselines + SFT-direct",
                             BASELINES + [f"{U}/qwen05b-sft-direct"], BASELINES + [f"{U}/qwen05b-sft-direct"])
NB["N6c_lmeval_pre"] = eval_nb("urdu-qwen-n6c-lmeval-pre", "c", "lm-eval for baselines + SFT-direct (re-run of N6a's lm-eval at batch 4)",
                               [], [], BASELINES + [f"{U}/qwen05b-sft-direct"])
NB["N6d_eval_abl"] = eval_nb("urdu-qwen-n6d-eval-abl", "d", "Q1 ablations u50 / u70 / u90", ABL, [])
NB["N6b_eval_post"] = eval_nb("urdu-qwen-n6b-eval-post", "b", "CPT-main, CPT->SFT",
                              [f"{U}/qwen05b-cpt-main", f"{U}/qwen05b-cpt-sft"], [f"{U}/qwen05b-cpt-sft"])

# ---------------------------------------------------------------- write
os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
for name, (slug, gpu, cells) in NB.items():
    nb = notebook(cells)
    if ACCOUNT == "a":
        json.dump(nb, open(os.path.join(ROOT, "notebooks", f"{name}.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    kd = os.path.join(ROOT, "kaggle", KDIR, slug); os.makedirs(kd, exist_ok=True)
    json.dump(nb, open(os.path.join(kd, "notebook.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    meta = {"id": f"{KU}/{slug}", "title": slug, "code_file": "notebook.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": [f"{KU}/hf-token-private"], "competition_sources": [], "kernel_sources": [],
            "model_sources": []}
    json.dump(meta, open(os.path.join(kd, "kernel-metadata.json"), "w"), indent=2)
    print(f"{name:20s} -> kaggle/{KDIR}/{slug}  gpu={gpu}  owner={KU}")
