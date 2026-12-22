"""solo_race.py -- average turns for one side to bank everything, played as well
as possible and ignoring the opponent (no walls, no captures).

Every unsaved piece on a goal it can bank from: endgame_table (the endgame
proper). One or two pieces still on their way: solved here by value iteration
over the real board distances, with the table as the end states. Same
simplification as the table: a piece already on its goal never steps off onto
the field (worth ~0.04 turns at most). None if a piece is on the rack or home,
more than MAX_OFF are on their way, or the state space passes CAP.
"""
import numpy as np

MAX_OFF, CAP = 2, 25000      # CAP covers two blanks out + one home (~17,000 states, a minute or so)
ROLLS = [(a, b, (1 if a == b else 2) / 36.0) for a in range(1, 7) for b in range(a, 7)]
_G = None


def _graph():
    """(tiles, D) for the empty board: D[tile index][n] = tile indices at shortest distance n."""
    global _G
    if _G is None:
        from game import Board
        b = Board()
        D = []
        for t in b.tiles:
            seen, front, rows = {t}, [t], [[t.index]]
            for _ in range(12):
                front = list({n for x in front for n in x.neighbors if n not in seen and n.type not in ('nogo', 'home')})
                seen.update(front)
                rows.append([x.index for x in front])
            D.append(rows)
        _G = ([(t.type, t.number) for t in b.tiles], D)
    return _G


def _home(pc):
    """The goal number this (label, tile) can bank from now, else 0. label 0 = blank."""
    typ, num = _graph()[0][pc[1]]
    return num if typ == 'save' and pc[0] in (0, num) else 0


def _canon(ps):
    ps = tuple(sorted(ps))
    if len(ps) == 1 and ps[0][0] and _home(ps[0]):
        ps = ((0, ps[0][1]),)                          # last-piece rule
    return ps


def _steps(ps, i, n):
    """Where piece i may go at distance n: anywhere, or goals only if it is already home."""
    T, D = _graph()
    out = D[ps[i][1]][n]
    return [t for t in out if T[t][0] == 'save'] if _home(ps[i]) else out


def _one(ps, d, skip=None):
    """(position, index moved) after one die, leaving piece `skip` to bank only. A banked piece becomes None."""
    live = [i for i, p in enumerate(ps) if p]
    homes = [_home(ps[i]) for i in live]
    top = max(homes) if homes and all(homes) else 0             # the higher-die rule needs the endgame
    seen = set()
    for i in live:
        if (ps[i], i == skip) in seen:
            continue
        seen.add((ps[i], i == skip))
        g = _home(ps[i])
        if g and (d == g or (ps[i][0] == 0 and g == top and d > g)):
            yield ps[:i] + (None,) + ps[i + 1:], i
        if i != skip:
            for t in _steps(ps, i, d):
                yield ps[:i] + ((ps[i][0], t),) + ps[i + 1:], i


def successors(ps, a, b):
    out = {ps}
    for x, y in ((a, b), (b, a)):
        for s1, i in _one(ps, x):
            out.add(s1)
            out.update(s2 for s2, _ in _one(s1, y, skip=i))
    for i in range(len(ps)):                           # one piece on both dice: its shortest route of a + b
        out.update(ps[:i] + ((ps[i][0], t),) + ps[i + 1:] for t in _steps(ps, i, a + b))
    return {_canon(p for p in s if p) for s in out}


def _table(ps):
    import features_v2 as F, goal_layout, json, os
    if F._TABLE is None:
        F._TABLE = json.load(open(goal_layout.table_path(os.path.dirname(os.path.abspath(__file__)))))
    mask, b = 0, [0] * 6
    for l, t in ps:
        g = _home((l, t))
        if l:
            mask |= 1 << (g - 1)
        else:
            b[g - 1] += 1
    return F._TABLE.get('%d:%s' % (mask, ''.join(map(str, b))))


def turns(ps):
    """Average turns to bank pieces ps = [(label, tile index)], or None."""
    start = _canon(ps)
    if all(_home(p) for p in start):
        return _table(start) if start else 0.0
    if sum(not _home(p) for p in start) > MAX_OFF:
        return None
    from array import array
    ids, todo, done, vals = {start: 0}, [start], {}, []    # done: endgame states, numbered -1, -2, ...
    idx, cut = array('i'), array('q')
    for s in todo:                                     # todo grows as states are found
        for a, b, _ in ROLLS:
            cut.append(len(idx))
            for q in successors(s, a, b):
                k = ids.get(q)
                if k is None:
                    k = done.get(q)
                if k is None:
                    if all(_home(p) for p in q):
                        v = _table(q) if q else 0.0
                        if v is None:
                            return None
                        vals.append(v)
                        k = done[q] = -len(vals)
                    else:
                        if len(ids) >= CAP:
                            return None
                        k = ids[q] = len(ids)
                        todo.append(q)
                idx.append(k)
    n = len(ids)
    idx, cut = np.array(idx, dtype=np.int64), np.array(cut, dtype=np.int64)
    idx[idx < 0] = n - 1 - idx[idx < 0]
    V = np.concatenate([np.full(n, 60.0), np.array(vals, dtype=float)])
    w = np.array([r[2] for r in ROLLS])
    for _ in range(2000):
        new = 1.0 + np.minimum.reduceat(V[idx], cut).reshape(n, len(ROLLS)) @ w
        gap = np.abs(new - V[:n]).max()
        V[:n] = new
        if gap < 1e-9:
            break
    return float(V[0])


def side_turns(board, player):
    if board.get_unentered_rack(player):
        return None
    ps = [p for p in board.pieces if p.player == player and p.rack is not board.get_save_rack(player)]
    if any(p.tile is None or p.tile is board.home_tile for p in ps):
        return None
    return turns([(p.number if p.number <= 6 else 0, p.tile.index) for p in ps])
