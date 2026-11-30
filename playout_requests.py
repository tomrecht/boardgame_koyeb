"""playout_requests.py -- answer owner's "Play this turn out" requests.

The game (Settings > Game log > Play this turn out) writes
playouts/req/<id>.json to the private games repo: the turn's START and END
positions (getGameState format, which Board.update_state reads) and the mover.
This script, run by .github/workflows/playout-requests.yml on a schedule:
  1. lists requests without a result (playouts/res/<id>.json);
  2. answers "was my move right, and if not, what was best?" (solve(): quick
     look at every legal move -> 21-roll check on the top QUICK_K -> its top
     DEEP_K + owner's move played out to the end in rounds of ROUND, the SAME
     dice for every move in playout i, clearly worse moves dropped each round,
     up to MAX_PLAYOUTS each);
  4. writes playouts/res/<id>.json + .md + pictures and opens an issue whose
     title and first line give the verdict, showing owner's move and the best
     other (more only when about as close). The workflow's bot ping emails it.

GOAL LAYOUTS (2026-11-07): a request made on another goal layout carries
`layout` ('sum7', 'B'; absent = today). goal_layout.py is read at import, so
main() groups the pending requests by layout and runs ONE CHILD PROCESS per
layout with GOAL_LAYOUT set and that layout's net: MODEL_<layout> (e.g.
MODEL_sum7) if given, else MODEL. Board, encoder, endgame table and the
pictures (board_png) then all follow the layout.

    GAMES_TOKEN=... MODEL=<ckpt.pt> [MODEL_sum7=<ckpt.pt>] python3 playout_requests.py [max_requests=4]
    [GOAL_LAYOUT=sum7] python3 playout_requests.py local <request.json> <out.md>     (no GitHub)
"""
import base64, copy, json, os, subprocess, sys, time, urllib.error, urllib.request

os.environ.setdefault('GATE_PREFILTER', '12,40,5')
os.environ.setdefault('BOARDGAME_DEVICE', 'cpu')
REPO = os.environ.get('GAMES_REPO', 'tomrecht/quahuru-games')
QUICK_K = int(os.environ.get('QUICK_K', '10'))      # quick-look candidates given the 21-roll check
DEEP_K = int(os.environ.get('DEEP_K', '4'))         # of those, played out (besides the owner's move)
ROUND = int(os.environ.get('ROUND', '64'))          # playouts per move per round
MAX_PLAYOUTS = int(os.environ.get('MAX_PLAYOUTS', '256'))
N_WORKERS = int(os.environ.get('N_WORKERS', str(os.cpu_count() or 4)))


def api(method, path, body=None):
    req = urllib.request.Request('https://api.github.com/repos/%s/%s' % (REPO, path), method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={'Authorization': 'Bearer ' + os.environ['GAMES_TOKEN'],
                                          'Accept': 'application/vnd.github+json',
                                          'User-Agent': 'quahuru-playouts'})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read() or b'null')
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def pending():
    req = api('GET', 'contents/playouts/req') or []
    res = api('GET', 'contents/playouts/res') or []
    done = {f['name'].rsplit('.', 1)[0] for f in res}
    return [f for f in req if f['name'].endswith('.json') and f['name'][:-5] not in done]


def _board(state, mover=None):
    from game import Board
    st = dict(state)
    if mover:
        st['currentTurn'] = mover
    b = Board()
    b.update_state(st)
    b._reachable_cache.clear()
    b.get_valid_moves()
    return b


def _one_thread():
    import torch
    torch.set_num_threads(1)


def _arm_job(a):
    """One playout of one arm. a = (model, state, mover, pair_repr|None, key)."""
    import ast
    import quiz_playout as QP
    model, state, mover, pair, key = a
    ag = QP._agent(model)
    b = _board(state, mover)
    if pair:
        for m in ast.literal_eval(pair):
            if m not in ((0, 0, 0), (1, 1, 1)):
                b.apply_move(m, switch_turn=False)
    return QP._playout(ag, b, mover, key)


def _paired(a, b):
    """Mean and 95% half-width of a - b over their common playouts (same dice)."""
    import numpy as np
    n = min(len(a['margins']), len(b['margins']))
    d = np.array(a['margins'][:n], float) - np.array(b['margins'][:n], float)
    return float(d.mean()), (float(1.96 * d.std(ddof=1) / np.sqrt(n)) if n > 1 and d.std() > 0 else 0.0)


def solve(r, model):
    """Was the owner's move right, and if not, which was best (owner, 2026-11-30)?
    1. every legal move, positions deduplicated, scored by the net's quick look;
    2. the quick top QUICK_K get the 21-roll check; its top DEEP_K + the owner's
       move are the candidates (the quick look alone is too noisy to pick them);
    3. playouts in rounds of ROUND (playout i = the same dice for every move);
       after each round a move clearly worse than the leader is dropped, until
       one move is left beside the owner's and the two are told apart, or
       every move has MAX_PLAYOUTS;
    4. verdict: the owner's move vs the best other move, paired difference."""
    import numpy as np
    import review_games as RG
    import quiz_best as QB
    from agent_gnn import SCORE_SCALE, NUM_PIECES
    t0 = time.time()
    mover = r['mover']
    b = _board(r['start'])
    ag = RG._agent(model)
    quick, rep = {}, {}
    for p in QB._pairs(b):
        k = QB._key(b, p)
        q = RG._shallow(ag, b, mover, p)
        if k not in quick or q > quick[k]:
            quick[k], rep[k] = q, p
    k_own = QB.canon(_board(r['end'], mover))
    deep = {}
    for k in sorted(quick, key=lambda k: -quick[k])[:QUICK_K] + ([k_own] if k_own in rep else []):
        if k not in deep:
            deep[k] = ag._deep_value(b, mover, rep[k]) / SCORE_SCALE * NUM_PIECES
    keys = [k for k in sorted(deep, key=lambda k: -deep[k]) if k != k_own][:DEEP_K] + [k_own]
    import quiz_build as QBuild
    arms = []
    for k in keys:
        legal = k in rep
        a = {'key': k, 'yours': k == k_own, 'legal': legal,
             'name': RG.pair_str(rep[k]) if legal else '(your move)',
             'pair': repr(rep[k]) if legal else None,
             'quick': round(quick[k], 3) if legal else None,
             'deep': round(deep[k], 3) if k in deep else None, 'margins': [], 'live': True}
        a['moves'] = QBuild.moves(b, a['pair']) if legal else []
        arms.append(a)
    yours = arms[-1]

    import multiprocessing as mp
    # SPAWN, not fork: the net is already loaded here, and forking after torch has
    # started its thread pool deadlocks on Linux (the GitHub job hung for hours).
    with mp.get_context('spawn').Pool(N_WORKERS, initializer=_one_thread) as pool:
        done = 0
        while done < MAX_PLAYOUTS:
            live = [a for a in arms if a['live']]
            jobs = []
            for a in live:
                state, pair = (r['end'], None) if a['pair'] is None else (r['start'], a['pair'])
                jobs += [(model, state, mover, pair, '%s:%d' % (r['id'], i)) for i in range(done, done + ROUND)]
            out = pool.map(_arm_job, jobs, chunksize=1)
            for j, a in enumerate(live):
                a['margins'] += out[j * ROUND:(j + 1) * ROUND]
            done += ROUND
            lead = max(live, key=lambda a: np.mean(a['margins']))
            for a in live:
                if a is not lead and not a['yours']:
                    d, ci = _paired(a, lead)
                    if d + ci < 0:
                        a['live'] = False
            rivals = [a for a in arms if a['live'] and not a['yours']]
            if not rivals:
                break
            if len(rivals) == 1:          # one rival left: stop once it vs yours is decided
                d, ci = _paired(rivals[0], yours)
                if abs(d) > ci:
                    break
    for a in arms:
        M = np.array(a['margins'], float)
        a['n'] = len(M)
        a['mean'] = round(float(M.mean()), 3)
        a['ci'] = round(float(1.96 * M.std(ddof=1) / np.sqrt(len(M))), 3)
        a['win'] = round(float((M > 0).mean()), 3)
        d, ci = _paired(a, yours)
        a['vs_yours'], a['vs_ci'] = round(d, 3), round(ci, 3)

    # The best other move = the leader among the others still in play at the end.
    others = [a for a in arms if not a['yours']]
    best = max([a for a in others if a['live']] or others, key=lambda a: a['mean']) if others else None
    if best is None:
        verdict = {'kind': 'only', 'text': 'Your move was the only one.'}
    elif best['vs_yours'] - best['vs_ci'] > 0:
        verdict = {'kind': 'worse', 'text': 'Your move was worse by %.2f ± %.2f points a game. Best: **%s**.'
                   % (best['vs_yours'], best['vs_ci'], say(best['name']))}
    elif best['vs_yours'] + best['vs_ci'] < 0:
        verdict = {'kind': 'best', 'text': 'Your move was the best. Next best, **%s**, is %.2f ± %.2f points a game behind.'
                   % (say(best['name']), -best['vs_yours'], best['vs_ci'])}
    else:
        verdict = {'kind': 'close', 'text': 'Too close to call: **%s** is %+.2f ± %.2f points a game against your move.'
                   % (say(best['name']), best['vs_yours'], best['vs_ci'])}
    # Shown: yours and the best other; more only if they are as close to the
    # top move as that (not clearly worse than it).
    top = max(arms, key=lambda a: a['mean'])
    shown = [yours] + ([best] if best else [])
    for a in sorted(others, key=lambda a: -a['mean']):
        if a not in shown and a['n'] == top['n'] and _paired(a, top)[0] + _paired(a, top)[1] >= 0 and len(shown) < 4:
            shown.append(a)
    for a in arms:
        a['shown'] = a in shown
        a.pop('live')
    import board_png
    for a in shown:
        a['png'] = board_png.render(b, a['moves'], '#7b4fe0' if a['yours'] else '#2b8a48')
    import goal_layout
    return {'id': r['id'], 'mover': mover, 'notation': RG.notation(b), 'n_moves': len(quick),
            'layout': goal_layout.NAME or 'today', 'net': os.path.basename(model),
            'arms': arms, 'verdict': verdict, 'sec': round(time.time() - t0),
            # the start position alone, shown before the moves (owner, 2026-11-30)
            'start_png': board_png.render(b, []),
            'anim': _anim(b, mover, [a for a in arms if a['shown']], board_png)}


def _anim(b, mover, arms, board_png):
    """One GIF: the start position, then each move by playout result, captioned."""
    d = [int(x.number) for x in b.dice]
    frames = [(board_png.render(b, []), 'Start: %s to move, roll %d-%d' % (mover.capitalize(), d[0], d[1]),
               '#28313b', 2500)]
    for rank, a in enumerate(sorted(arms, key=lambda a: -a['mean']), 1):
        frames.append((a['png'], '%d. %s%s · avg margin %+.2f' % (rank, say(a['name']), ' (yours)' if a['yours'] else '', a['mean']),
                       '#7b4fe0' if a['yours'] else '#2b8a48', 3000))
    return board_png.gif(frames)


def pic(rid, k):
    """File name of a result picture: k = 'anim' (the GIF), 'start' or arm index."""
    return '%s-%s.%s' % (rid, k, 'gif' if k == 'anim' else 'png')


def say(name):
    """'x>3.2(2) x>G1(5)' -> 'blank → 3.2 (2), blank → G1 (5)'."""
    import re
    out = []
    for h in name.split():
        m = re.match(r'^(\w+)>([^()]+)\((\d+)\)$', h)
        if h == 'pass':
            out.append('no move')
        elif not m:
            out.append(h)
        else:
            pc = 'blank' if m.group(1) == 'x' else m.group(1)
            out.append('block-save' if m.group(2) == '0' else
                       ('bank %s (%s)' % (pc, m.group(3)) if m.group(2) == 'bank' else '%s → %s (%s)' % (pc, m.group(2), m.group(3))))
    return ', '.join(out)


def report(res, img=lambda k: pic('ID', k)):
    """Markdown report: the verdict, then the GIF and stills of the SHOWN moves
    (owner's and the best other; more only when about as close). img(k) is the
    URL of arm k's picture ('start' = start position alone, 'anim' = the GIF)."""
    arms = sorted([(k, a) for k, a in enumerate(res['arms']) if a.get('shown', True)], key=lambda ka: -ka[1]['mean'])
    n_all = len(res['arms'])
    lines = [res['verdict']['text'], '',
             '%s to move. %d of %d legal results were checked; the best %d by that check and yours were played '
             'to the end of the game by the champion for both sides, playout i throwing the same dice for every move, '
             'clearly worse moves dropped after each round. ± = 95%% range.'
             % (res['mover'].capitalize(), min(QUICK_K, res['n_moves']), res['n_moves'], n_all - 1), '',
             '![start position, then each move](%s)' % img('anim'), '',
             '### Start position', '', '![start position](%s)' % img('start'), '']
    for rank, (k, a) in enumerate(arms, 1):
        tag = ' — **your move**' if a['yours'] else ''
        lines += ['### %d. %s%s' % (rank, say(a['name']), tag), '',
                  'Average final margin **%+.2f ± %.2f** over %d playouts, won %.0f%%%s. Champion\'s estimate %s (quick) / %s (21-roll check).'
                  % (a['mean'], a['ci'], a['n'], 100 * a['win'],
                     '' if a['yours'] else ', vs your move %+.2f ± %.2f' % (a['vs_yours'], a['vs_ci']),
                     ('%+.2f' % a['quick']) if a.get('quick') is not None else '-',
                     ('%+.2f' % a['deep']) if a.get('deep') is not None else '-'),
                  '', '![%s](%s)' % (say(a['name']), img(k)), '']
    dropped = [a for a in res['arms'] if not a.get('shown', True)]
    if dropped:
        lines += ['Also played out and clearly behind: ' + '; '.join(
            '%s %+.2f (%d)' % (say(a['name']), a['mean'], a['n']) for a in sorted(dropped, key=lambda a: -a['mean'])), '']
    lay = res.get('layout', 'today')
    lines += ['Position: `%s` · %d legal results · %d s%s' % (res['notation'], res['n_moves'], res['sec'],
              '' if lay == 'today' else ' · goal layout **%s**, net `%s`' % (lay, res.get('net', '?')))]
    return '\n'.join(lines)


def title(res):
    """Issue title: the verdict, so the email subject answers the question."""
    v, y = res['verdict'], next(a for a in res['arms'] if a['yours'])
    best = max((a for a in res['arms'] if not a['yours'] and a.get('shown')), key=lambda a: a['mean'], default=None)
    if v['kind'] == 'worse':
        return 'Playout: %s -- worse by %.2f; best %s' % (say(y['name']), best['vs_yours'], say(best['name']))
    return 'Playout: %s -- %s' % (say(y['name']), {'best': 'best', 'close': 'too close to call', 'only': 'only move'}[v['kind']])


def _fetch(f):
    meta = api('GET', 'contents/playouts/req/' + f['name'])
    r = json.loads(base64.b64decode(meta['content']).decode())
    r['id'] = f['name'][:-5]
    return r


def _layout_of(r):
    return r.get('layout') or 'today'


def _model_for(layout):
    return os.environ.get('MODEL_' + layout) or os.environ['MODEL']


def main(maxn=4):
    """Parent: group pending requests by goal layout, one child per layout."""
    import goal_layout
    todo = pending()[:maxn]
    print(len(todo), 'request(s)', flush=True)
    by = {}
    for f in todo:
        by.setdefault(_layout_of(_fetch(f)), []).append(f['name'][:-5])
    failed = 0
    for layout, ids in by.items():
        if layout != 'today' and layout not in goal_layout.NAMED:
            print('skipping %d request(s) on unknown layout %r' % (len(ids), layout), flush=True)
            continue
        env = dict(os.environ, PLAYOUT_IDS=','.join(ids), MODEL=_model_for(layout))
        env.pop('GOAL_LAYOUT', None)
        if layout != 'today':
            env['GOAL_LAYOUT'] = layout
        print('layout %s: %d request(s), net %s' % (layout, len(ids), env['MODEL']), flush=True)
        failed += subprocess.call([sys.executable, '-u', os.path.abspath(__file__), 'child'], env=env) != 0
    if failed:
        sys.exit(1)


def child():
    """One layout's requests (PLAYOUT_IDS), under the GOAL_LAYOUT the parent set."""
    import goal_layout
    model = os.environ['MODEL']
    want = (goal_layout.NAME or 'today')
    for rid in os.environ['PLAYOUT_IDS'].split(','):
        r = _fetch({'name': rid + '.json'})
        assert _layout_of(r) == want, (rid, _layout_of(r), want)
        res = solve(r, model)
        pics = [('anim', res.pop('anim')), ('start', res.pop('start_png'))] + \
               [(k, a.pop('png')) for k, a in enumerate(res['arms']) if 'png' in a]
        for k, data in pics:
            api('PUT', 'contents/playouts/res/' + pic(rid, k),
                {'message': 'playout picture ' + rid, 'content': base64.b64encode(data).decode()})
        md = report(res, lambda k: pic(rid, k))
        print(md, flush=True)
        for name, body in (('%s.json' % rid, json.dumps(res)), ('%s.md' % rid, md)):
            api('PUT', 'contents/playouts/res/' + name,
                {'message': 'playout result ' + rid, 'content': base64.b64encode(body.encode()).decode()})
        page = 'https://github.com/%s/blob/main/playouts/res/%s.md' % (REPO, rid)
        body = report(res, lambda k: 'https://github.com/%s/blob/main/playouts/res/%s?raw=true' % (REPO, pic(rid, k)))
        tag = '' if want == 'today' else '[%s] ' % want
        iss = api('POST', 'issues', {'title': tag + title(res),
                                     'body': body + '\n\n[Report page with pictures](%s)' % page})
        # The workflow's bot ping reads this list (listing issues right after
        # creating one can miss it: #13 got no ping on 2026-11-30).
        if os.environ.get('ISSUES_OUT') and iss:
            with open(os.environ['ISSUES_OUT'], 'a') as f:
                f.write('%d %s\n' % (iss['number'], iss['html_url']))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'local':
        r = json.load(open(sys.argv[2]))
        r.setdefault('id', 'local')
        import goal_layout
        if _layout_of(r) != (goal_layout.NAME or 'today'):
            sys.exit('request is on layout %s; run with GOAL_LAYOUT=%s' % (_layout_of(r), _layout_of(r)))
        res = solve(r, os.environ.get('MODEL', 'distill_cand13.pt'))
        base = sys.argv[3].rsplit('.', 1)[0]
        open(pic(base, 'anim'), 'wb').write(res.pop('anim'))
        open(pic(base, 'start'), 'wb').write(res.pop('start_png'))
        for k, a in enumerate(res['arms']):
            if 'png' in a:
                open(pic(base, k), 'wb').write(a.pop('png'))
        md = report(res, lambda k: pic(os.path.basename(base), k))
        open(sys.argv[3], 'w').write(md)
        print(md)
    elif len(sys.argv) > 1 and sys.argv[1] == 'child':
        child()
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
