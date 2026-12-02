"""2026-12-02: the retry_label run hit GitHub's API rate limit (16 parallel pollers) and abandoned
runs that were still playing. Collect every retry run's games once all are finished (one list call
per 5 min), then replay whatever is still missing at par 4, then hand back to run.sh."""
import os, re, json, time, subprocess, gzip, sys
sys.path.insert(0, os.getcwd())
os.environ.setdefault('REMOTE_QUEUE_MIN', '300')
from remote_play import remote_play, _salvage, _gh
from distill_run import retry_label
OUT = 'distill_sum7_e3/labels_0.jsonl.gz'
CK = ['/Users/tomrecht/quahuru-train/distill_sum7_e2/cand_1.pt']
ENV = {'START_POOL': 'start_pool.jsonl', 'START_FRAC': '0.3', 'MAX_REPLIES': '0',
       'CC_DEEP': 'exact2', 'GOAL_LAYOUT': 'sum7', 'T': '3', 'K': '3'}
log = open('distill_sum7_e3/run.log').read()
log = log[log.index('retrying 169'):]
runs = re.findall(r'label x\d+ on 1 shards, seeds (\d+)\.\., run \S+/runs/(\d+)', log)
print(f'[collect] {len(runs)} retry runs', flush=True)

def have():
    return {r['seed'] for r in _salvage('label', OUT) if r.get('kind') == 'game'}

def append(path):
    h = have()
    new = [r for r in _salvage('label', path)]
    seeds = {r['seed'] for r in new if r.get('kind') == 'game'}
    if seeds and not (seeds & h):
        with gzip.open(OUT, 'at') as f:
            for r in new: f.write(json.dumps(r) + '\n')
    os.remove(path)
    return len(seeds - h)

for f in sorted(os.listdir('distill_sum7_e3')):          # tmp files the killed retry left
    if '.retry' in f:
        print(f'[collect] {f}: +{append(os.path.join("distill_sum7_e3", f))}', flush=True)
ids = {i for _, i in runs}
while True:
    st = json.loads(_gh('run', 'list', '-w', 'cloud-play.yml', '-L', '60', '--json',
                        'databaseId,status,conclusion', retries=5).stdout)
    st = {str(x['databaseId']): x for x in st if str(x['databaseId']) in ids}
    left = [i for i in ids if st.get(i, {}).get('status') != 'completed']
    if not left: break
    print(f'[collect] {len(left)} retry runs still going', flush=True)
    time.sleep(300)
for seed, i in runs:
    if st[i]['conclusion'] != 'success': continue
    tmp = f'{OUT}.col{i}'
    try:
        remote_play('label', CK, 4, int(seed), tmp, env=ENV, shards=1, attach=i)
    except Exception as e:
        print(f'[collect] {i} failed: {e!r}', flush=True)
    if os.path.exists(tmp):
        print(f'[collect] run {i} seeds {seed}..: +{append(tmp)}', flush=True)
h = have()
print(f'[collect] missing now {sum(391000000 + k not in h for k in range(1000))}', flush=True)
retry_label(CK, 1000, 391000000, OUT, ENV, par=8)
