"""2026-12-03: a GitHub 502 made remote_play abandon it1's label run 47114666589 while it was still
playing (304 of 1,000 games collected). Re-attach to that run, wait for it, take its full output
(a superset of what was collected), replay what is still missing on GitHub, then run.sh resumes."""
import os, sys, shutil
sys.path.insert(0, os.getcwd())
os.environ.setdefault('REMOTE_QUEUE_MIN', '300'); os.environ.setdefault('REMOTE_TIMEOUT_MIN', '1800')
from remote_play import remote_play, _salvage
from distill_run import retry_label
OUT = 'distill_sum7_e3/labels_1.jsonl.gz'; TMP = OUT + '.attach'
CK = ['/Users/tomrecht/quahuru-train/distill_sum7_e3/cand_0.pt']
ENV = {'START_POOL': 'start_pool.jsonl', 'START_FRAC': '0.3', 'MAX_REPLIES': '0',
       'CC_DEEP': 'exact2', 'GOAL_LAYOUT': 'sum7', 'T': '3', 'K': '3'}
SB = 391010000
games = lambda p: {r['seed'] for r in _salvage('label', p) if r.get('kind') == 'game'}
remote_play('label', CK, 1000, SB, TMP, env=ENV, shards=250, attach='47114666589')
a, b = games(TMP), games(OUT)
print(f'[collect1] attach {len(a)} games, had {len(b)}, superset {b <= a}', flush=True)
if b <= a:
    shutil.move(TMP, OUT)
else:
    sys.exit('[collect1] attach output is not a superset; stopping for a human')
retry_label(CK, 1000, SB, OUT, ENV)
