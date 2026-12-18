"""Step 2 of ROADMAP D (match awareness round 2): labels for the outcome head.

The shipped net plays both sides (app config: prefilter 12/40/5, hand rules,
endgame lookahead) and NOBODY CALLS A DRAW: the draw move is removed from every
move list, so a game always runs to a win (or the turn cap). Each turn records
the mover's AFTERSTATE (the position the search scores, serialize_board format)
and the net's value of it. The game ENDS the moment a draw becomes callable
(seal rule: 6 rounds + a seal, or 15): the match is zero-sum, so one side always
prefers the draw to playing on and calls it -- and a fortress played on often
never ends at all. Labels on every record:
  dc   the game ended because a draw became callable;
  dcn  turns from this record to that point (None if not);
  m    the final margin from the mover's view (None if dc or the turn cap).
STALLS ARE OVERSAMPLED BY BRANCHING: at a turn start with a piece sealed and
1-5 no-save rounds, the game is copied and played on B more times with fresh dice
(at most 2 branch points per game; branches do not branch), plus one FORCED-BREAK
branch: for its first 2 turns, a mover who can leave fewer pieces sealed plays
the best-ranked pair that does (so 'if I break it now' has examples).

Run with the TRAINING branch's code on the path (layout-aware game.py):
    cd <train-features-v2 checkout> && GOAL_LAYOUT=sum7 N_WORKERS=4 \\
      python3 <this file> <net> out.jsonl <games> [seed_base]
One line per played game (branches are lines of their own, 'br' = parent seed).
Resumes by seed. OUT_GZ=1 writes gzip (members appended; zcat reads them)."""
import copy, gzip, json, os, random, sys
import multiprocessing as mp
sys.path.insert(0, os.getcwd())
_AG = None
NET = None
MAX_TURNS = int(os.environ.get('MAX_TURNS', '300'))
BRANCHES = int(os.environ.get('BRANCHES', '4'))
BRANCH_POINTS = int(os.environ.get('BRANCH_POINTS', '2'))
DRAW = (1, 1, 1)


def _agent():
    global _AG
    if _AG is None:
        from agent_gnn import GNNAgent
        _AG = GNNAgent(weights_path=NET, use_prefilter=True, prefilter_top_k=40,
                       prefilter_min_k=5, first_move_prefilter=12)
        _AG.endgame_lookahead = True
        # the readout's INPUT (the frozen trunk's output) is kept per record, so
        # the head is fitted without re-encoding a million positions
        ro = getattr(getattr(_AG.model, 'model', _AG.model), 'readout', None)
        if ro is not None:
            ro.register_forward_hook(lambda mod, i, o: _GRAB.__setitem__('x', i[0].detach()))
    return _AG


_GRAB = {}


def _emb():
    import base64, numpy as np
    x = _GRAB.get('x')
    if x is None:
        return None
    return base64.b64encode(x.reshape(-1).numpy().astype(np.float16).tobytes()).decode()


def _n_sealed(b):
    return sum(1 for q in b.pieces if b.piece_sealed(q))


def _breaking_pair(ag, b, p, moves):
    """The best-ranked pair after which fewer pieces are sealed, or None."""
    ranked = ag.select_move_pair(moves, b, p, return_scores=True)
    if isinstance(ranked, tuple):
        return None
    k0 = _n_sealed(b)
    for _sc, pair in ranked[:60]:
        c = copy.deepcopy(b)
        for m in pair:
            if m != (0, 0, 0):
                c.apply_move(m, switch_turn=False)
        if _n_sealed(c) < k0:
            return pair
    return None


def _run(b, seed, may_branch, force_break=0):
    """Play b to the end; returns (record dict, branch starts [(board, seed)])."""
    from game_worker import serialize_board
    from agent_gnn import NUM_PIECES
    ag = _agent()
    recs, callable_at, branches = [], [], []
    for t in range(MAX_TURNS):
        w, s = b.check_game_over()
        if w:
            break
        if b.draw_callable:
            callable_at.append(len(recs))      # callable before record len(recs)
            break
        if (may_branch and len(branches) < BRANCH_POINTS and 1 <= b.no_save_turns <= 5
              and b.any_sealed()):
            branches.append(copy.deepcopy(b))
        p = b.current_player
        moves = [m for m in b.get_valid_moves() if m != DRAW]
        pair = None
        if t < force_break:
            pair = _breaking_pair(ag, b, p, moves)
        if pair is None:
            pair = ag.select_move_pair(moves, b, p)
        if isinstance(pair, tuple) and len(pair) == 3:
            pair = (pair, (0, 0, 0))
        for m in pair:
            if m != (0, 0, 0):
                b.apply_move(m, switch_turn=False)
        w2, s2 = b.check_game_over()
        _GRAB.clear()
        v = float(ag.model(ag._encode_after(b, p))) * NUM_PIECES
        e = _emb()
        if w2:
            v = float((1 if w2 == p else -1) * s2)
        recs.append({'p': p[0], 'v': round(v, 3), 'n': b.no_save_turns,
                     'sl': bool(b.any_sealed()), 'e': e, 'x': serialize_board(b)})
        b.switch_turn()
    w, s = b.check_game_over()
    if callable_at:
        w = None
    for i, r in enumerate(recs):
        later = [j for j in callable_at if j > i]
        r['dc'] = bool(later)
        r['dcn'] = (later[0] - i) if later else None
        r['m'] = (int(s) if r['p'] == w[0] else -int(s)) if w else None
    return {'winner': w, 'margin': int(s) if w else 0, 'turns': len(recs), 'recs': recs}, branches


def play(seed):
    import numpy as np
    from game import Board
    random.seed(seed); np.random.seed(seed % (2 ** 31 - 1))
    out, br = _run(Board(), seed, True)
    out['seed'] = seed
    res = [out]
    for k, b0 in enumerate(br):
        for j in range(BRANCHES + 1):
            s2 = seed * 100 + k * 10 + j
            random.seed(s2); np.random.seed(s2 % (2 ** 31 - 1))
            b = copy.deepcopy(b0)
            for d in b.dice:                 # the branch's own roll
                if not d.used:
                    d.roll()
            o, _ = _run(b, s2, False, force_break=2 if j == BRANCHES else 0)
            o['seed'] = s2; o['br'] = seed
            if j == BRANCHES:
                o['fb'] = 1
            res.append(o)
    return res


def _init(net):
    global NET
    NET = net


def main(net, out, n, base=600_000_000):
    gz = os.environ.get('OUT_GZ') == '1'
    op = (lambda m: gzip.open(out, m + 't')) if gz else (lambda m: open(out, m))
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)['seed'] for l in op('r')}
    seeds = [base + k for k in range(n) if base + k not in done]
    ctx = mp.get_context('spawn')
    with ctx.Pool(int(os.environ.get('N_WORKERS', '4')), initializer=_init, initargs=(net,)) as pool, \
            op('a') as f:
        for i, rs in enumerate(pool.imap_unordered(play, seeds), 1):
            for r in rs:
                f.write(json.dumps(r, separators=(',', ':')) + '\n')
            f.flush()
            if i % 10 == 0:
                print(i, 'games', flush=True)


if __name__ == '__main__':
    main(os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), int(sys.argv[3]),
         int(sys.argv[4]) if len(sys.argv) > 4 else 600_000_000)
