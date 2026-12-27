#!/usr/bin/env bash
# Status of all project kernels on both accounts:  bash kaggle/kstatus.sh [slug ...]
K="$(dirname "$0")/../../.venv/bin/kaggle"
st() { for i in 1 2 3; do o=$("$@" 2>&1 | tail -1); case "$o" in *KernelWorkerStatus*) echo "${o##*.}" | tr -d '"'; return;; esac; sleep 5; done; echo "net-err"; }
for d in kernels:bakhatnasar kernels_b:khalaa; do
  dir=${d%%:*}; user=${d##*:}
  for p in "$(dirname "$0")/$dir"/*/; do
    slug=$(basename "$p"); [ $# -gt 0 ] && [[ ! " $* " =~ " $slug " ]] && continue
    if [ "$user" = khalaa ]; then s=$(KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token_b)" st "$K" kernels status "$user/$slug"); else s=$(st "$K" kernels status "$user/$slug"); fi
    case "$s" in *404*|*"not found"*|*Not*) continue;; esac
    printf "%-12s %-32s %s\n" "$user" "$slug" "$s"
  done
done
