#!/bin/bash
# CPT-main (A) finishes -> CPT-SFT (khalaa) -> N6b eval (khalaa). Each step starts only if the previous model is final on the Hub.
cd "$(dirname "$0")/.."
PY=../.venv/bin/python; KG=../.venv/bin/kaggle; TB="$(cat ~/.kaggle/access_token_b)"
final() { $PY -W ignore -c "
from huggingface_hub import HfApi
fs=HfApi().list_repo_files('$1'); print('yes' if 'model.safetensors' in fs and not any(f.startswith('last-checkpoint/') for f in fs) else 'no')" 2>/dev/null | tail -1; }
wait_k() { sleep 240; while true; do s=$(bash kaggle/kstatus.sh $1 | grep "$2"); echo "$(date +%T) $s"; echo "$s" | grep -qE "COMPLETE|ERROR|CANCEL" && return; sleep 240; done; }
push_b() { for i in 1 2 3 4 5 6; do o=$(KAGGLE_API_TOKEN="$TB" timeout 60 $KG kernels push -p kaggle/kernels_b/$1 --accelerator NvidiaTeslaT4 2>&1 | tail -1); echo "$(date +%T) $o"; echo "$o" | grep -q successfully && return 0; sleep 60; done; return 1; }
wait_k urdu-qwen-n3-cpt-main bakhatnasar
[ "$(final bakhat125/qwen05b-cpt-main)" = yes ] || { echo "STOP: cpt-main not final"; exit 1; }
push_b urdu-qwen-n5-cpt-sft || exit 1
wait_k urdu-qwen-n5-cpt-sft khalaa
[ "$(final bakhat125/qwen05b-cpt-sft)" = yes ] || { echo "STOP: cpt-sft not final"; exit 1; }
push_b urdu-qwen-n6b-eval-post || exit 1
wait_k urdu-qwen-n6b-eval-post khalaa
echo "CHAIN DONE"
