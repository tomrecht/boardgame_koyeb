"""race_sim.py -- how long one side needs to bank everything from any position, played out alone
(no walls, no captures) by a simple rule: steps, banking and dice spread in one number.

Each turn, of all the ways to play the roll, take the one that (owner, 2026-12-22)
  1. brings home or banks the most pieces;
  2. leaves the fewest pieces more than 6 steps out, then the fewest steps beyond 6
     (inside 6 a piece needs one particular number wherever it stands, so closer is no better);
  3. leaves the pieces needing the most different numbers.
Rack and captured pieces enter by the game's rules, nothing is banked before the rack is empty. Once every
piece is on a goal it can bank from, endgame_table gives the exact rest. Not best play: solo_race is exact
where it applies; this is for everything else."""
import random
from solo_race import _graph, _home, _canon, _steps, _table

HORIZON = 5
_INFO = {}


def _info(p):
    """(home?, steps beyond 6, bit mask of the numbers that bring it home or bank it)"""
    v = _INFO.get(p)
    if v is None:
        g = _home(p)
        if g:
            v = (1, 0, 1 << g)
        else:
            T, D = _graph()
            ds = [n for n in range(1, 13) if any(T[t][0] == 'save' and p[0] in (0, T[t][1]) for t in D[p[1]][n])]
            near = min(ds, default=13)
            v = (0, max(0, near - 6), sum(1 << n for n in ds if n <= 6))
        _INFO[p] = v
    return v


def _score(s):
    ps, rack, banked = s
    home = far = over = mask = 0
    for p in ps:
        h, o, m = _info(p)
        home += h
        far += o > 0
        over += o
        mask |= m
    return (2 * banked + home, -far - len(rack), -over - len(rack), bin(mask).count('1'),
            -sum(m.bit_length() for h, _, m in (_info(p) for p in ps if not p[0]) if h))      # then blanks on low goals


def _half(s, d, H, moved=False):
    """States after one die, H = the home tile's index; a moved or entered piece is put last. moved: the last
    piece already moved this turn, so it may only bank (one piece on both dice goes by its shortest route: _turn)."""
    ps, rack, banked = s
    cap = [i for i, p in enumerate(ps) if p[1] == H]
    out = []
    if not cap and rack:
        out += [(ps + ((rack[0], t),), rack[1:], banked) for t in _graph()[1][H][d]]
    homes = [_home(p) for p in ps]
    top = max(homes) if not rack and homes and all(homes) else 0
    done = set()
    for i in cap or range(len(ps)):
        p = ps[i]
        stay = moved and i == len(ps) - 1
        if (p, stay) in done:
            continue
        done.add((p, stay))
        rest = ps[:i] + ps[i + 1:]
        g = homes[i]
        if g and not rack and (d == g or (p[0] == 0 and g == top and d > g)):
            out.append((rest, rack, banked + 1))
        if not stay:
            out += [(rest + ((p[0], t),), rack, banked) for t in _steps(ps, i, d)]
    return out


def _turn(s, a, b, H, beam=10):
    ps, rack, _ = s
    cap = sum(p[1] == H for p in ps)
    best = None
    for x, y in ((a, b), (b, a)) if a != b else ((a, b),):
        first = _half(s, x, H)
        if not cap and rack:                            # one die must bring in the front rack piece: play it first
            first = [f for f in first if len(f[1]) < len(rack)]
        first.sort(key=_score, reverse=True)
        for f in first[:beam]:
            for q in [f] + _half(f, y, H, moved=f[2] == s[2]):
                if best is None or _score(q) > best[0]:
                    best = (_score(q), q)
    # one piece on both dice, by its shortest route
    if cap <= 1:
        if cap or not rack:
            both = [(ps[:i] + ps[i + 1:] + ((p[0], t),), rack, s[2]) for i, p in enumerate(ps)
                    if not cap or p[1] == H for t in _steps(ps, i, a + b)]
        else:
            both = [(ps + ((rack[0], t),), rack[1:], s[2]) for t in _graph()[1][H][a + b]]
        for q in both:
            if best is None or _score(q) > best[0]:
                best = (_score(q), q)
    q = best[1] if best else s
    if not rack and not cap and _score(s) > _score(q):
        q = s                                           # passing is better
    return (_canon(q[0]) if not q[1] else q[0], q[1], q[2])


def play(ps, rack, key, n=200):
    """{'turns': average turns to bank everything, 'se', 'five': pieces brought home or banked in the next
    HORIZON turns} over n runs. Run i throws the same dice for every position given the same key."""
    from game import Board
    H = Board().home_tile.index
    T, F = [], []
    start = (_canon(ps) if not rack else tuple(ps), tuple(rack), 0)
    for i in range(n):
        rng = random.Random('%s:%d' % (key, i))
        s, t, end = start, 0, None
        a0 = 2 * s[2] + sum(_home(p) > 0 for p in s[0])
        five = None
        while end is None or five is None:
            if end is None and not s[1] and all(_home(p) for p in s[0]):
                v = _table(s[0]) if s[0] else 0.0
                if v is not None:
                    end = t + v
            if t == HORIZON or not s[0] and not s[1]:
                five = five if five is not None else 2 * s[2] + sum(_home(p) > 0 for p in s[0]) - a0
            if end is not None and five is not None or t > 200:
                break
            s = _turn(s, rng.randint(1, 6), rng.randint(1, 6), H)
            t += 1
        T.append(end)
        F.append(five)
    m = sum(T) / n
    return {'turns': m, 'se': (sum((v - m) ** 2 for v in T) / (n - 1) / n) ** 0.5, 'five': sum(F) / n}


def side(board, player, key, n=200):
    lab = lambda p: p.number if p.number <= 6 else 0
    ps = [(lab(p), p.tile.index) for p in board.pieces if p.player == player and p.tile is not None
          and p.rack is not board.get_save_rack(player)]
    return play(tuple(ps), [lab(p) for p in board.get_unentered_rack(player)], key, n)
