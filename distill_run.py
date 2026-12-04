"""distill_run.py -- expert iteration: label with the close-call search, distil
into the net, keep it only if it beats the champion on fresh seeds.

Per iteration k:
  1. LABEL    close_call.py label <champion> T K  -> distill/labels_k.jsonl.gz
              (self-play, search on both sides; SEED_BASE 91M + 10k*k)
  2. TRAIN    distill_train.py on the last REPLAY files, warm start = champion
              -> distill/cand_k.pt
  3. CONFIRM  confirm_match.py cand_k champion CONFIRM_PAIRS, app config, fresh
              seed block (93M + 10k*k) -> promote iff paired mean > BAR
  The champion labels the next round, so a promotion compounds.

    BOARDGAME_DEVICE=cpu PYTHONHASHSEED=0 N_WORKERS=8 \
      nohup python -u distill_run.py >> distill/run.log 2>&1 &

Every step is resumable (each script skips finished games; a finished step is
recorded in distill/state.json), so rerunning the same command continues.

Knobs (env; defaults are a first guess):
    START=fv2C_it55.pt  ITERS=6  T=3  K=3  GAMES=300  REPLAY=2
    CONFIRM_PAIRS=300  BAR=0.0
    TRAIN_ARGS='--epochs 8 --lr 2e-5 --td-w 0.5 --rank-w 0'
    MAX_REPLIES (passed through to labelling; 0 = full 21-roll search)
    REMOTE=1  play LABEL and CONFIRM on GitHub Actions (remote_play.py; the
              branch must be pushed), TRAIN locally. REMOTE_SHARDS (20).
              Same seeds as a local run, so the two are interchangeable.
    START_POOL / START_FRAC (labelling games from owner's positions; default
    start_pool.jsonl at 0.3 if present)
    DISTILL_DIR (default distill)  run directory: state.json, labels, cands
    CC_DEEP=exact2  label with the exact two-turn search (close_call.py; ~20x the
              1-ply cost: use REMOTE_SHARDS ~ GAMES/4 to stay under the 6 h job limit)
    GOAL_LAYOUT (goal_layout.py)   train on another goal numbering; passed on
              to every step, local and GitHub. Start pool relabelled.
"""
import json, math, os, shlex, subprocess, sys, time

D = os.environ.get('DISTILL_DIR', 'distill')
PY = sys.executable
E = os.environ
START = E.get('START', 'fv2C_it55.pt')
ITERS = int(E.get('ITERS', '6'))
T, K = E.get('T', '3'), E.get('K', '3')
GAMES = E.get('GAMES', '300')
REPLAY = int(E.get('REPLAY', '2'))
CONFIRM_PAIRS = E.get('CONFIRM_PAIRS', '300')
BAR = float(E.get('BAR', '0.0'))
REMOTE = E.get('REMOTE', '0') == '1'
# Added to every label/confirm seed base, so a new run does not replay an earlier
# run's seeds (both used 91M/93M + 10,000 x iteration until 2026-11-24).
SEED_OFF = int(E.get('SEED_OFF', '0'))
TRAIN_ARGS = shlex.split(E.get('TRAIN_ARGS', '--epochs 8 --lr 2e-5 --td-w 0.5 --rank-w 0'))


def paired(path):
    per = {}
    for l in open(path):
        r = json.loads(l)
        per.setdefault(r['seed'], {})[r['a_white']] = r['a_margin']
    u = [0.5 * (v[True] + v[False]) for v in per.values() if len(v) == 2]
    n = len(u)
    m = sum(u) / n
    se = math.sqrt(sum((x - m) ** 2 for x in u) / (n - 1) / n)
    return m, se, n


def run(cmd, env_extra, log):
    env = dict(E, **env_extra)
    print('$', ' '.join(cmd), ' '.join(f'{k}={v}' for k, v in env_extra.items()), flush=True)
    with open(log, 'a') as fh:
        rc = subprocess.call(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if rc:
        sys.exit(f'step failed (exit {rc}); see {log}')


def retry_label(ckpts, n, seed_base, out, env, per=4, par=None, rounds=None):
    """Up to REMOTE_RETRY_ROUNDS (3) rounds of _retry_round while any game is missing."""
    rounds = rounds or int(E.get('REMOTE_RETRY_ROUNDS', '3'))
    miss = None
    for r in range(rounds):
        miss = _retry_round(ckpts, n, seed_base, out, env, per, par)
        if not miss:
            break
    return miss


def _retry_round(ckpts, n, seed_base, out, env, per=4, par=None):
    """Re-run the label games lost with their shards (GitHub shuts a runner down
    now and then and the whole shard's games go: ~10% of exact2 shards on
    2026-11-30) as small GitHub runs, `per` seeds a shard, `par` at a time, and
    append what comes back to `out`. Returns the games still missing; the local
    run plays those. A local exact2 game is ~1.4 core-h on the M4, so 100 lost
    games would cost ~a day here against ~2.5 h on GitHub."""
    # par: 16 pollers at a 30 s poll hit the 5,000/h API limit; retries poll every 120 s, so 18 fit
    # (GitHub runs ~20 jobs at once, so par 8 left half the capacity idle)
    par = par or int(E.get("REMOTE_RETRY_PAR", "18"))
    os.environ['REMOTE_POLL_S'] = '120'
    from concurrent.futures import ThreadPoolExecutor
    from remote_play import remote_play, _salvage
    n, seed_base = int(n), int(seed_base)        # GAMES arrives as a string from the env
    have = {r['seed'] for r in _salvage('label', out) if r.get('kind') == 'game'}
    lost = [seed_base + k for k in range(n) if seed_base + k not in have]
    blocks = []
    for s in lost:                               # contiguous runs of seeds, at most `per` long
        if blocks and s == blocks[-1][-1] + 1 and len(blocks[-1]) < per:
            blocks[-1].append(s)
        else:
            blocks.append([s])
    print(f'[remote] retrying {len(lost)} lost game(s) on GitHub in {len(blocks)} run(s)', flush=True)

    def one(i):
        b = blocks[i]
        time.sleep(10 * (i % par))               # stagger the dispatches
        tmp = f'{out}.retry{i}'
        try:
            remote_play('label', ckpts, len(b), b[0], tmp, env=env, shards=1)
        except Exception as e:
            print(f'[remote] retry {i} (seeds {b[0]}..{b[-1]}) failed: {e!r}', flush=True)
        return tmp

    with ThreadPoolExecutor(par) as ex:
        tmps = list(ex.map(one, range(len(blocks))))
    with open(out, 'ab') as fo:                  # gzip members concatenate into valid gzip
        for t in tmps:
            if os.path.exists(t):
                fo.write(open(t, 'rb').read())
                os.remove(t)
    have = {r['seed'] for r in _salvage('label', out) if r.get('kind') == 'game'}
    miss = sum(seed_base + k not in have for k in range(n))
    print(f'[remote] after retries: {miss} game(s) missing', flush=True)
    return miss


def try_remote(st, save, mode, ckpts, n, seed_base, out, env=None):
    """Play a step on GitHub (REMOTE=1). True = the cloud finished it. False =
    the local script must run, and it resumes from whatever landed in `out`
    (both resume by seed). ANY failure falls back to local, so an unattended run
    never stalls on GitHub; two failures in a row turn the cloud off for the
    rest of the run."""
    if not REMOTE or st.get('remote_off'):
        return False
    if os.path.exists(out):
        # A label file from an interrupted attempt: replay its missing games on GitHub first
        # (2026-12-04: ~25% of exact2 shards are lost; local play is ~12 min a game on the M4).
        if mode == 'label' and E.get('REMOTE_RETRY', '1') != '0':
            try:
                if retry_label(ckpts, n, seed_base, out, env) == 0:
                    return True
            except Exception as e:
                print(f'[remote] retry FAILED: {e!r}', flush=True)
        print(f'[remote] {out} exists from an earlier attempt; finishing it locally', flush=True)
        return False
    # REMOTE_ATTACH=<run id>: a restarted driver collects the label run it had
    # already launched instead of dispatching a new one (used once, then dropped).
    attach = E.pop('REMOTE_ATTACH', None) if mode == 'label' else None
    try:
        from remote_play import remote_play
        miss = remote_play(mode, ckpts, n, seed_base, out, env=env, attach=attach)
        if miss and mode == 'label' and E.get('REMOTE_RETRY', '1') != '0':
            miss = retry_label(ckpts, n, seed_base, out, env)
    except Exception as e:                       # incl. RemoteError, network, gh missing
        print(f'[remote] FAILED: {e!r}; running this step locally', flush=True)
        miss = None
    if miss == 0:
        st['remote_fails'] = 0
        save()
        return True
    # A few lost shards (a runner dies now and then, GitHub keeps no log) are not
    # a cloud failure: the local run plays the missing games, and the cloud stays
    # on. Only an exception or a large shortfall counts towards switching it off.
    units = int(n) * (2 if mode == 'confirm' else 1)
    if miss is not None and miss <= max(8, 0.05 * units):
        print(f'[remote] {miss} game(s) missing (lost shard?); local plays them, cloud stays on', flush=True)
        return False
    st['remote_fails'] = st.get('remote_fails', 0) + 1
    if st['remote_fails'] >= 2:
        st['remote_off'] = True
        print('[remote] two failures in a row: local for the rest of this run '
              '(delete "remote_off" from state.json to retry the cloud)', flush=True)
    save()
    if miss:
        print(f'[remote] {miss} game(s) missing; the local run plays them', flush=True)
    return False


def main():
    os.makedirs(D, exist_ok=True)
    sp = os.path.join(D, 'state.json')
    st = json.load(open(sp)) if os.path.exists(sp) else \
        {'champion': os.path.abspath(START), 'iter': 0, 'done': {}, 'history': []}
    save = lambda: json.dump(st, open(sp, 'w'), indent=1)
    lay = E.get('GOAL_LAYOUT', '') or 'today'
    if st.setdefault('goal_layout', lay) != lay:     # labels/cands are layout-specific
        sys.exit(f"{sp} was started with GOAL_LAYOUT={st['goal_layout']}, not {lay}")
    pool = E.get('START_POOL', 'start_pool.jsonl' if os.path.exists('start_pool.jsonl') else '')
    lab_env = {'START_POOL': pool, 'START_FRAC': E.get('START_FRAC', '0.3'),
               'MAX_REPLIES': E.get('MAX_REPLIES', '0')}
    # CC_DEEP=exact2: the two-turn teacher (close_call.py); must reach the shards too
    if E.get('CC_DEEP'):
        lab_env['CC_DEEP'] = E['CC_DEEP']
    # GOAL_LAYOUT (goal_layout.py) must reach the GitHub shards too; local
    # steps inherit it from this process's environment.
    lay_env = {'GOAL_LAYOUT': E['GOAL_LAYOUT']} if E.get('GOAL_LAYOUT') else {}
    lab_env.update(lay_env)
    while st['iter'] < ITERS:
        k = st['iter']
        done = st['done'].setdefault(str(k), {})
        champ = st['champion']
        print(f'=== iteration {k}: champion {champ}', flush=True)
        lab = os.path.join(D, f'labels_{k}.jsonl.gz')
        if not done.get('label'):
          if not try_remote(st, save, 'label', [champ], GAMES, SEED_OFF + 91_000_000 + 10_000 * k, lab,
                            env=dict(lab_env, T=T, K=K)):
            run([PY, '-u', 'close_call.py', 'label', champ, T, K, GAMES, lab],
                dict(lab_env, SEED_BASE=str(SEED_OFF + 91_000_000 + 10_000 * k)), os.path.join(D, f'label_{k}.log'))
          done['label'] = True; save()
        cand = os.path.abspath(os.path.join(D, f'cand_{k}.pt'))
        if not done.get('train'):
            files = [os.path.join(D, f'labels_{j}.jsonl.gz') for j in range(max(0, k - REPLAY + 1), k + 1)]
            run([PY, '-u', 'distill_train.py', '--data', *files, '--load', champ, '--save', cand,
                 '--log', os.path.join(D, 'train_log.jsonl'), *TRAIN_ARGS],
                {}, os.path.join(D, f'train_{k}.log'))
            done['train'] = True; save()
        conf = os.path.join(D, f'confirm_{k}.jsonl')
        if not done.get('confirm'):
          if not try_remote(st, save, 'confirm', [cand, champ], CONFIRM_PAIRS,
                            SEED_OFF + 93_000_000 + 10_000 * k, conf, env=lay_env or None):
            run([PY, '-u', 'confirm_match.py', cand, champ, CONFIRM_PAIRS, conf],
                {'SEED_BASE': str(SEED_OFF + 93_000_000 + 10_000 * k)}, os.path.join(D, f'confirm_{k}.log'))
          done['confirm'] = True; save()
        m, se, n = paired(conf)
        promote = m > BAR
        print(f'iteration {k}: cand vs champion {m:+.3f} (95% CI {m - 1.96 * se:+.3f} .. '
              f'{m + 1.96 * se:+.3f}, {n} pairs) -> {"PROMOTE" if promote else "keep champion"}', flush=True)
        st['history'].append({'iter': k, 'cand': cand, 'champion': champ, 'mean': m, 'se': se,
                              'pairs': n, 'promoted': promote})
        if promote:
            st['champion'] = cand
        st['iter'] = k + 1
        save()
    print('DONE', json.dumps(st['history'], indent=1))


if __name__ == '__main__':
    main()
