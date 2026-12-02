#!/bin/zsh
# 2026-12-02: iteration 0 lost 268 label games (runner shutdowns); retry_label crashed (n as str,
# fixed). Play the remaining missing games on GitHub, then resume the driver (it finds the label
# file, the local close_call plays only what is still missing, then trains).
cd /Users/tomrecht/quahuru-train
export PATH=/opt/homebrew/bin:$PATH GOAL_LAYOUT=sum7
.venv/bin/python -u - <<'PY' >> distill_sum7_e3/run.log 2>&1
from distill_run import retry_label
env = {'START_POOL': 'start_pool.jsonl', 'START_FRAC': '0.3', 'MAX_REPLIES': '0',
       'CC_DEEP': 'exact2', 'GOAL_LAYOUT': 'sum7', 'T': '3', 'K': '3'}
retry_label(['/Users/tomrecht/quahuru-train/distill_sum7_e2/cand_1.pt'], 1000, 391000000,
            'distill_sum7_e3/labels_0.jsonl.gz', env)
PY
exec zsh distill_sum7_e3/run.sh
