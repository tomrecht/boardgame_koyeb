#!/bin/zsh
# e3 final (cand_1) vs the shipped e2/cand_1, sum7, 3,000 fresh pairs (seeds 395M), on GitHub.
cd /Users/tomrecht/quahuru-train
export PATH=/opt/homebrew/bin:$PATH GOAL_LAYOUT=sum7
.venv/bin/python -u - <<'PY'
from remote_play import remote_play
remote_play('confirm', ['distill_sum7_e3/cand_1.pt', 'distill_sum7_e2/cand_1.pt'], 3000, 395000000,
            'distill_sum7_e3/direct_vs_e2.jsonl', env={'GOAL_LAYOUT': 'sum7'})
PY
.venv/bin/python confirm_match.py analyze distill_sum7_e3/direct_vs_e2.jsonl > distill_sum7_e3/DIRECT.txt 2>&1
git add -f distill_sum7_e3/DIRECT.txt distill_sum7_e3/direct.sh distill_sum7_e3/direct_vs_e2.jsonl
git commit -qm "e3 cand_1 vs e2 cand_1 direct, sum7, 3,000 pairs: $(tail -1 distill_sum7_e3/DIRECT.txt)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push -q
