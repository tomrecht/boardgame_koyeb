"""playout_why.py -- why one move did better than another in the playouts.

Trace watches one playout (quiz_playout._playout(..., rec=Trace(...))) and never
touches the game. Times are half-turns since the move under test; the report
turns them into turns. Sides are 'us' (the mover of the tested move) and 'op'.
A piece keeps its ORIGINAL number after the last-piece rule blanks it.
"""
import math

Z = 2.6            # a difference is 'clear' beyond this many SEs (many are tested at once)
LATE = 3           # reached its goal this many turns or fewer before the end = late
SEALED = 2         # sealed at the start of this many own turns = sealed counts as the cause
BEHIND = 3         # this many pieces never on a goal = well behind, no single piece to blame


_FREE = {}


def free_route(board, p):
    """Steps from p to the nearest goal it can be saved from with no walls anywhere."""
    k = (p.tile.index, p.number if p.number <= 6 else 0, tuple(t.number for t in board.tiles if t.type == 'save'))
    if k not in _FREE:
        seen, front, n = {p.tile}, [p.tile], 0
        while front:
            n += 1
            front = list({q for t in front for q in t.neighbors if q not in seen and q.type not in ('nogo', 'home')})
            seen.update(front)
            if any(t.type == 'save' and k[1] in (0, t.number) for t in front):
                break
        _FREE[k] = n
    return _FREE[k]


class Trace:
    def __init__(self, board, us):
        self.side = {p: ('us' if p == us else 'op') for p in ('white', 'black')}
        self.lab = {id(p): (str(p.number) if p.number <= 6 else 'x%d' % p.number) for p in board.pieces}
        self.k = 0
        z = lambda f: {'us': f(), 'op': f()}
        self.eg, self.egt = z(lambda: None), z(int)
        self.arr, self.cap, self.seal, self.idle, self.det = z(dict), z(list), z(dict), z(int), z(dict)
        self._look(board)

    def _saved(self, b, p):
        return p.rack is not None and p.rack is b.get_save_rack(p.player)

    def _look(self, b):
        for pl, s in self.side.items():
            ps = [p for p in b.pieces if p.player == pl]
            for p in ps:
                l = self.lab[id(p)]
                if p.can_be_saved():
                    self.arr[s].setdefault(l, self.k)
                else:
                    self.arr[s].pop(l, None)           # stepped off again: only the final arrival counts
            if not b.get_unentered_rack(pl) and all(p.can_be_saved() for p in ps):
                if self.eg[s] is None:
                    self.eg[s] = self.k
                self.egt[s] += 1

    def _clear(self, b):
        b._distance_cache.clear(); b._blocked_key_cache.clear()

    def move(self, b):
        """After each half-move."""
        q = b.moves[-1]['captured_piece'] if b.moves else None
        if q is not None:
            self.cap[self.side[q.player]].append([self.lab[id(q)], self.k + 1])

    def turn(self, b):
        """After the turn's moves, before the dice pass."""
        self.k += 1
        mover = b.current_player
        self.idle[self.side[mover]] += sum(not d.used for d in b.dice)
        self._clear(b)
        for p in b.pieces:                              # sealed as its own turn begins
            if p.player == mover or p.tile is None or p.can_be_saved():
                continue
            s, l = self.side[p.player], self.lab[id(p)]
            if b.piece_sealed(p):
                self.seal[s][l] = self.seal[s].get(l, 0) + 1
            else:                                       # open, but walls make the route longer
                x = b.shortest_route_to_goal(p) - free_route(b, p)
                if x:
                    self.det[s][l] = self.det[s].get(l, 0) + x
        self._clear(b)
        self._look(b)

    def end(self, b, margin):
        left = {'us': [], 'op': []}
        self._clear(b)
        for p in b.pieces:
            if not self._saved(b, p):
                left[self.side[p.player]].append([self.lab[id(p)], int(p.can_be_saved()), int(b.piece_sealed(p))])
        self._clear(b)
        return {'m': margin, 'T': self.k, 'eg': self.eg, 'egt': self.egt, 'arr': self.arr,
                'cap': self.cap, 'seal': self.seal, 'det': self.det, 'idle': self.idle, 'left': left}


def loss_reason(t, s):
    """Main reason side s lost game t: (kind, piece label or None, cause or None)."""
    left, arr, T = t['left'][s], t['arr'][s], t['T']
    capt = {l for l, _ in t['cap'][s]}
    seal = t['seal'][s]

    def cause(l):
        return 'sealed' if seal.get(l, 0) >= SEALED else 'captured' if l in capt else 'slow'
    off = [l for l, on, _ in left if not on]
    if len(off) >= BEHIND:
        return ('behind', None, None)
    num_off = [l for l in off if l[0] != 'x']
    if num_off:
        rank = {'sealed': 0, 'captured': 1, 'slow': 2}
        l = min(num_off, key=lambda l: (rank[cause(l)], -seal.get(l, 0), l))
        return ('left' if t['eg'][s] is not None else 'never', l, cause(l))
    if off:
        l = min(off, key=lambda l: {'sealed': 0, 'captured': 1, 'slow': 2}[cause(l)])
        return ('never', 'x', cause(l))     # never in the endgame, or a blank stepped off its goal and didn't get back
    num_on = [l for l, on, _ in left if on and l[0] != 'x']
    late = [l for l in num_on if arr.get(l, 0) > 0 and (T - arr[l]) / 2 <= LATE]
    if late:
        l = max(late, key=lambda l: arr[l])
        return ('late', l, cause(l))
    # Everything home, but one numbered piece kept this side out of the endgame
    # (a late blank is just the race: blanks are interchangeable).
    o = 'op' if s == 'us' else 'us'
    a = sorted(((k, l) for l, k in arr.items()), reverse=True)
    if a and a[0][1][0] != 'x' and t['eg'][s] and t['eg'][o] is not None and t['eg'][s] - t['eg'][o] >= 4 and len(a) > 1 and a[0][0] - a[1][0] >= 4:
        l = a[0][1]
        return ('held', l, cause(l))
    if num_on:
        return ('stuck', min(num_on, key=lambda l: arr.get(l, 0)), None)
    return ('race', None, None)


def piece(l):
    return 'a blank' if l == 'x' else 'the %s' % l


def reason_text(kind, l):
    if l == 'x' and kind == 'never':
        return 'still short of the endgame when the game ended, only blanks out'
    a = 'a' if l == 'x' else 'its'
    return {'never': '%s never reached %s goal' % (piece(l), a),
            'left': '%s stepped off its goal and never got back' % piece(l),
            'late': '%s reached %s goal too late' % (piece(l), a),
            'held': '%s came in late and held up the endgame' % piece(l),
            'stuck': '%s sat on its goal waiting for its number' % piece(l),
            'behind': '%d or more pieces never reached a goal' % BEHIND,
            'race': 'lost the race with only blanks left, all on goals'}[kind]


def _diff(x, y):
    """Paired x - y over the common playouts: mean, SE."""
    n = min(len(x), len(y))
    d = [a - b for a, b in zip(x[:n], y[:n])]
    m = sum(d) / n
    return m, math.sqrt(sum((v - m) ** 2 for v in d) / max(1, n - 1) / n)


def _clear_diff(x, y):
    m, se = _diff(x, y)
    return abs(m) > Z * se and m != 0


def _avg(v):
    return sum(v) / len(v) if v else 0.0


def _leftover(ts, s, l):
    """Per game, how many of side s's pieces l (a number, or 'x') were left; a draw scores 0 for both."""
    return [0 if t['m'] == 0 else sum((q[0][0] if l == 'x' else q[0]) == l for q in t['left'][s]) for t in ts]


SPENT = 'Turns spent in the endgame'


def _own_turns(t, s):
    """Turns side s had after the tested move (the opponent moves first)."""
    return (t['T'] + 1) // 2 if s == 'op' else t['T'] // 2


def _reach(ts, s):
    v = [t['eg'][s] / 2 for t in ts if t['eg'][s] is not None]
    return round(_avg(v), 2) if v else None


FACTS = [
    ('Reached the endgame first', '%', lambda t, s, o: _first(t, s, o)),
    ('Never reached the endgame', '%', lambda t, s, o: float(t['eg'][s] is None)),
    (SPENT, '', lambda t, s, o: t['egt'][s] / 2),
    ('Pieces captured', '', lambda t, s, o: len(t['cap'][s])),
    ('Pieces fully sealed for %d+ turns' % SEALED, '', lambda t, s, o: sum(v >= SEALED for v in t['seal'][s].values())),
    ('Dice left unused', '%', lambda t, s, o: t['idle'][s] / max(1, 2 * _own_turns(t, s))),
]


def _first(t, s, o):
    a, b = t['eg'][s], t['eg'][o]
    return float(a is not None and (b is None or a < b))


def _lead(ts):
    """Games where both sides got there: how many turns before op us reached the endgame (negative = after)."""
    v = [(t['eg']['op'] - t['eg']['us']) / 2 for t in ts if None not in t['eg'].values()]
    return [round(_avg(v), 2), len(v)]


def _pieces(ts, s, l):
    """Side s's piece l (a number, or 'x' = all its blanks), per game over ts."""
    mine = lambda q: (q[0] if q[0] == 'x' else q) == l
    left = [q for t in ts if t['m'] for q in t['left'][s] if mine(q[0])]
    seal = [v for t in ts for q, v in t['seal'][s].items() if mine(q) and v >= SEALED]
    n = len(ts)
    return {'left': len(left) / n, 'on_goal': sum(q[1] for q in left) / n,
            'extra': _avg(_count(ts, s, l, 'det')),
            'sealed': len(seal) / n, 'sealed_turns': _avg(seal),
            'captured': sum(mine(q) for t in ts for q, _ in t['cap'][s]) / n}


def _count(ts, s, l, what):
    """Per game: times side s's piece l was captured ('cap') / pieces fully sealed SEALED+ turns
    ('seal') / extra steps walls put on its open routes, averaged over side s's turns ('det')."""
    mine = lambda q: (q[0] if q[0] == 'x' else q) == l
    if what == 'cap':
        return [sum(mine(q) for q, _ in t['cap'][s]) for t in ts]
    if what == 'det':
        return [sum(v for q, v in t.get('det', {}).get(s, {}).items() if mine(q)) / max(1, _own_turns(t, s)) for t in ts]
    return [sum(mine(q) and v >= SEALED for q, v in t['seal'][s].items()) for t in ts]


def direct(b, mover):
    """What the tested move itself did, read off the position right after it (b, dice not passed):
    pieces it captured, and per opposing piece whether it is now fully sealed and how many extra
    steps walls add to its route. Blanks are pooled under 'x'."""
    lab = lambda p: str(p.number) if p.number <= 6 else 'x'
    out = {'took': sorted(lab(m['captured_piece']) for m in b.moves if m['captured_piece'] is not None), 'walls': {}}
    b._distance_cache.clear(); b._blocked_key_cache.clear()
    for p in b.pieces:
        if p.player == mover or p.tile is None or p.can_be_saved():
            continue
        w = out['walls'].setdefault(lab(p), {'sealed': 0, 'extra': 0})
        if b.piece_sealed(p):
            w['sealed'] += 1
        else:
            w['extra'] += b.shortest_route_to_goal(p) - free_route(b, p)
    return out


def race(b, mover):
    """Steps left right after a move (b from after()): per side the open-board total (own goal for a
    numbered piece, nearest for a blank, 7 from the rack) and each numbered piece's [open, with walls],
    the latter None when fully sealed."""
    b._distance_cache.clear(); b._blocked_key_cache.clear()
    out = {}
    for s in ('us', 'op'):
        side = mover if s == 'us' else 'black' if mover == 'white' else 'white'
        total, d = 0, {}
        for p in b.pieces:
            if p.player != side or p.rack in (b.white_saved, b.black_saved):
                continue
            if p.tile is None:
                n = [7, 7]
            elif p.can_be_saved():
                n = [0, 0]
            else:
                n = [free_route(b, p), None if b.piece_sealed(p) else b.shortest_route_to_goal(p)]
            total += n[0]
            if p.number <= 6:
                d[str(p.number)] = n + [p.tile is None]
        out[s] = {'total': total, 'pieces': d}
    # The number each of the mover's pieces needs: to bank (rack empty), or to reach its nearest goal.
    rack = b.get_unentered_rack(mover)
    need = {}
    for p in b.pieces:
        if p.player != mover or p.tile is None or p.rack is b.get_save_rack(mover):
            continue
        bank = p.can_be_saved()
        if bank and rack:
            continue
        n = p.tile.number if bank else 0 if b.piece_sealed(p) else b.shortest_route_to_goal(p)
        need.setdefault(str(n if 1 <= n <= 6 else 0), []).append([str(p.number) if p.number <= 6 else 'x', bool(bank)])
    out['need'] = need
    return out


def progress(b, player):
    """Pieces brought home (1 each) and banked (2 each) so far: what race_sim's five-turn count adds to."""
    saved = b.get_save_rack(player)
    return 2 * len(saved) + sum(p.player == player and p.rack is not saved and p.tile is not None and p.can_be_saved() for p in b.pieces)


def alone(b, mover, key, n=400):
    """race_sim for both sides of the position b."""
    import race_sim
    return {s: race_sim.side(b, p, key, n) for s, p in (('us', mover), ('op', 'black' if mover == 'white' else 'white'))}


def reply_split(ag, b, mover):
    """The 21-roll check (close_call._deep_value) of the position right after a move, kept roll by roll:
    [d1, d2, chance, value to the mover in points, whether the net's best reply captures]."""
    from close_call import ROLLS
    from agent_gnn import SCORE_SCALE, NUM_PIECES
    opp = 'black' if mover == 'white' else 'white'
    mine = len(b.white_saved if mover == 'white' else b.black_saved)
    out, was = [], ag._inner
    snap = ag._enter_opponent_turn_deterministic(b)
    ag._inner = True
    try:
        for d1, d2, pr in ROLLS:
            for die, n in zip(b.dice, (d1, d2)):
                die.number, die.used = n, False
            b._reachable_cache.clear()
            l = super(type(ag), ag).select_move_pair(b.get_valid_moves(), b, opp, True)
            if not (isinstance(l, list) and l):
                out.append([d1, d2, pr, 0.0, False])
                continue
            v, pair = max(l, key=lambda x: x[0])
            root = len(b.moves)
            for m in pair:
                if m not in ((0, 0, 0), (1, 1, 1)):
                    b.apply_move(m, switch_turn=False)
            hit = any(m['captured_piece'] is not None for m in b.moves[root:])
            while len(b.moves) > root:
                b.undo_last_move()
            out.append([d1, d2, pr, float(mine - NUM_PIECES if v == float('inf') else -v / SCORE_SCALE * NUM_PIECES), hit])
    finally:
        ag._inner = was
        ag._restore_turn_state(b, snap)
    return out


def right_after(w, mover):
    """Table of the position right after each move: race, distances, the opponent's reply."""
    if not w.get('race'):
        return []
    opp = 'Black' if mover == 'white' else 'White'
    other = 'the next best' if w['kind'] == 'best' else 'the other move' if w['kind'] == 'close' else 'the best move'
    y, o = w['race']['yours'], w['race']['other']
    T = ['### Right after each move', '', '| | Your move | %s |' % (other[0].upper() + other[1:]), '|---|---|---|']
    row = lambda h, a, c: T.append('| %s | %s | %s |' % (h, a, c))
    sim, solo = w.get('alone'), w.get('solo') or {}
    exact = {}
    if sim:
        turns = {}
        for q, who in (('us', 'You'), ('op', opp)):
            e = [(solo.get(k) or {}).get(q) for k in ('yours', 'other')]
            exact[q] = None not in e
            turns[q] = e if exact[q] else [sim[k][q]['turns'] for k in ('yours', 'other')]
            row('%s: turns to bank everything, left alone%s' % (who, '' if exact[q] else ' (about)'), *(('%.2f' if exact[q] else '%.1f') % v for v in turns[q]))
        lead = lambda v: 'level' if abs(v) < 0.05 else '%.1f turns %s' % (abs(v), 'ahead' if v > 0 else 'behind')
        row('You in the race', *(lead(b_ - a_) for a_, b_ in zip(turns['us'], turns['op'])))
        now = w.get('gained') or {'yours': 0, 'other': 0}
        row('You: pieces brought home or banked, by this move and in your next 5 turns, left alone', *('%.1f' % (now[k] + sim[k]['us']['five']) for k in ('yours', 'other')))
        row('%s: pieces brought home or banked in its next 5 turns, left alone' % opp, *('%.1f' % sim[k]['op']['five'] for k in ('yours', 'other')))

    def needs(q):
        out = []
        for n in '1234560':
            for bank in (False, True):
                ls = sorted(l for l, k in q['need'].get(n, []) if k == bank)
                x = ls.count('x')
                t = ', '.join(['the ' + l for l in ls if l != 'x'] + (['a blank' if x == 1 else '%d blanks' % x] if x else []))
                if t:
                    out.append('**%s**: %s%s' % (n if n != '0' else 'further out', t, ' (to bank)' if bank else ''))
        return ' · '.join(out) or '-'
    row('Number each of your pieces needs', needs(y), needs(o))

    def dist(d):
        if d is None:
            return 'banked'
        free, real, rack = d
        return ('on the rack' if rack else 'on it' if free == 0 else 'fully sealed (%d without walls)' % free if real is None
                else '%d' % real if real == free else '%d (%d without walls)' % (real, free))
    for s, who in (('us', 'Your'), ('op', opp + "'s")):
        for l in sorted(set(y[s]['pieces']) | set(o[s]['pieces'])):
            a, c = (dist(q[s]['pieces'].get(l)) for q in (y, o))
            if a != c or (s == 'us' and a not in ('on it', 'banked')):
                row("%s %s: steps to its goal" % (who, l), a, c)
    T += ['', ('"Left alone" = no walls and no captures. ' + ('' if all(exact.values()) else '"About" = simple play, simulated: bring home or bank as many '
               'pieces as possible, get the rest within 6 steps, spread the numbers needed. ') if sim else '') + '%s moves next.' % opp, '']
    R = w.get('replies')
    if not R:
        return T
    n = sum(b[3] > a[3] for a, b in zip(R['yours'], R['other']))
    val = lambda q, hit=None: (lambda v: '-' if not v else '%+.2f' % (sum(x[2] * x[3] for x in v) / sum(x[2] for x in v)))(
        [x for x in q if hit is None or x[4] == hit])
    pct = lambda q: _pct(sum(x[2] for x in q if x[4]))
    T += ["**%s's next roll**, by the net's own estimate of your average final margin after its best reply (not playouts). %s is ahead after %s of the 21 rolls."
          % (opp, other[0].upper() + other[1:], 'all' if n == 21 else 'none' if n == 0 else n), '',
          '| | Your move | %s |' % (other[0].upper() + other[1:]), '|---|---|---|']
    row('Rolls on which %s captures' % opp, pct(R['yours']), pct(R['other']))
    row('Your margin when it captures', val(R['yours'], True), val(R['other'], True))
    row("Your margin when it doesn't", val(R['yours'], False), val(R['other'], False))
    row('Your margin over all rolls', val(R['yours']), val(R['other']))
    return T + ['']


def _soon(ts, s, l):
    """Per game: was side s's piece l captured at the first chance (k = 1 the opponent's reply, 2 the mover's next turn)?"""
    k0 = 1 if s == 'us' else 2
    return [float(any((q[0] if q[0] == 'x' else q) == l and k == k0 for q, k in t['cap'][s])) for t in ts]


def summarise(other, yours, kind):
    """Compare your move's traces with the other move's (lists in playout order). JSON-ready."""
    n = min(len(other), len(yours))
    B, Y = other[:n], yours[:n]
    out = {'kind': kind, 'n': n, 'gap': _avg([t['m'] for t in B]) - _avg([t['m'] for t in Y]),
           'pieces': [], 'facts': [], 'lead': {'other': _lead(B), 'yours': _lead(Y)},
           'length': {'other': _avg([t['T'] / 2 for t in B]), 'yours': _avg([t['T'] / 2 for t in Y])},
           'reach': {s: {'other': _reach(B, s), 'yours': _reach(Y, s)} for s in ('us', 'op')}, 'reasons': [], 'totals': []}
    for s, sign in (('us', -1), ('op', 1)):
        labels = {q for t in B + Y for q in [l for l, _, _ in t['left'][s]] + list(t['seal'][s]) + list(t.get('det', {}).get(s, {})) + [l for l, _ in t['cap'][s]]}
        for l in sorted({q[0] if q[0] == 'x' else q for q in labels}):
            b, y = _leftover(B, s, l), _leftover(Y, s, l)
            # A final margin IS the loser's leftover pieces, so the gap splits exactly by piece.
            out['pieces'].append({'side': s, 'piece': l, 'other': _pieces(B, s, l), 'yours': _pieces(Y, s, l),
                                  'pts': sign * (_avg(b) - _avg(y)), 'clear': _clear_diff(b, y),
                                  'clear_sealed': _clear_diff(_count(B, s, l, 'seal'), _count(Y, s, l, 'seal')),
                                  'clear_extra': _clear_diff(_count(B, s, l, 'det'), _count(Y, s, l, 'det')),
                                  'soon': {'yours': _avg(_soon(Y, s, l)), 'other': _avg(_soon(B, s, l)),
                                           'clear': _clear_diff(_soon(B, s, l), _soon(Y, s, l))},
                                  'clear_captured': _clear_diff(_count(B, s, l, 'cap'), _count(Y, s, l, 'cap'))})
        o = 'op' if s == 'us' else 'us'
        for name, unit, f in FACTS:
            b, y = [f(t, s, o) for t in B], [f(t, s, o) for t in Y]
            out['facts'].append({'side': s, 'name': name, 'unit': unit, 'other': _avg(b), 'yours': _avg(y),
                                 'clear': _clear_diff(b, y)})
        lost = [[loss_reason(t, s) if t['m'] and (t['m'] < 0) == (s == 'us') else None for t in ts] for ts in (B, Y)]
        both = [r for r in lost[0] + lost[1] if r]
        for k in sorted({r[:2] for r in both}, key=lambda k: -sum(r[:2] == k for r in both)):
            b, y = [[float(r is not None and r[:2] == k) for r in rs] for rs in lost]
            cs = [[r[2] for r in rs if r and r[:2] == k] for rs in (lost[1], lost[0])]      # yours, other
            why = [[c] + [v.count(c) / len(v) if v else 0.0 for v in cs] for c in ('sealed', 'captured')
                   if any(len(v) >= 3 and v.count(c) >= len(v) / 3 for v in cs)]
            out['reasons'].append({'side': s, 'piece': k[1], 'kind': k[0], 'text': reason_text(*k), 'cause': why, 'other': _avg(b),
                                   'yours': _avg(y), 'clear': _clear_diff(b, y)})
        # All the losses put down to one numbered piece, whatever became of it.
        for l in sorted({r[1] for r in both if r[1] and r[1] != 'x'}):
            if len({r[0] for r in both if r[1] == l}) > 1:
                b, y = [[float(r is not None and r[1] == l) for r in rs] for rs in lost]
                out['totals'].append({'side': s, 'piece': l, 'other': _avg(b), 'yours': _avg(y), 'clear': _clear_diff(b, y)})
    return out


def _pct(v):
    return '%.0f%%' % (100 * v)


def _cause(r):
    """Share of these losses with the piece fully sealed / captured on the way, your move / the other."""
    return ''.join(' (%s in %s / %s of these)' % (('a blank ' if r['piece'] == 'x' else '') + {'sealed': 'fully sealed', 'captured': 'captured'}[c], _pct(y), _pct(o))
                   for c, y, o in r['cause'])


def why_lines(w, mover):
    """(short text for the top of the report, tables for the bottom), lists of markdown lines."""
    opp = 'Black' if mover == 'white' else 'White'
    who = {'us': 'your', 'op': opp + "'s"}
    other = 'the next best' if w['kind'] == 'best' else 'the other move' if w['kind'] == 'close' else 'the best move'
    names = lambda s, l: '%s %s' % (who[s], 'blanks' if l == 'x' else l)
    cap = lambda t: t[0].upper() + t[1:]
    owned = lambda s, t: (t.replace('a blank', 'one of %s blanks' % who[s], 1) if t.startswith('a blank')
                          else who[s] + t[3:] if t.startswith('the ')
                          else '%s %s' % ('you' if s == 'us' else opp, t) if t.startswith('lost')
                          else '%s %s' % ('you were' if s == 'us' else opp + ' was', t) if t.startswith('still short')
                          else t.replace('pieces', 'of %s pieces' % who[s], 1))
    top = []
    if w['kind'] == 'close':
        top = ['**Why:** too close to call, so no reason is given. The tables at the end show how the games went.', '']
    else:
        # Only what the move itself does, or what follows at once, counts as a reason: later captures and
        # walls are the net's own choices (owner, 2026-12-22). Whole-game figures stay in the tables.
        now = w.get('direct') or {k: {'took': [], 'walls': {}} for k in ('yours', 'other')}
        wall = lambda k, l, c: now[k]['walls'].get(l, {}).get(c, 0)

        # How the OPPONENT loses mostly mirrors the mover winning sooner. It is a reason only for a piece
        # one of the two moves hinders more, straight away.
        def real(r):
            if r['side'] == 'us':
                return True
            l, more = r['piece'], 1 if r['yours'] > r['other'] else -1
            p = next((p for p in w['pieces'] if p['side'] == 'op' and p['piece'] == l), None)
            took = now['yours']['took'].count(l) - now['other']['took'].count(l)
            return l is not None and (any((wall('yours', l, c) - wall('other', l, c)) * more > 0 for c in ('sealed', 'extra')) or took * more > 0
                                      or (p is not None and p['soon']['clear'] and (p['soon']['yours'] - p['soon']['other']) * more > 0))
        rs = sorted((r for r in w['reasons'] if r['clear'] and real(r) and abs(r['yours'] - r['other']) >= 0.1),
                    key=lambda r: -abs(r['yours'] - r['other']))
        # What your move costs and what it gains, against the other move (owner, 2026-12-22).
        costs, gains, notes = [], [], []

        def put(side, yours_more, text):
            (costs if yours_more == (side == 'us') else gains).append(text)

        def mirror(r):
            # Fewer losses with a piece waiting on its goal, only because it gets there less often: no gain.
            q = next((q for q in w['totals'] if q['side'] == r['side'] and q['piece'] == r['piece']), None)
            return r['kind'] == 'stuck' and q is not None and (q['yours'] - q['other']) * (r['yours'] - r['other']) < 0
        share = lambda q: '%s after your move, %s after %s.' % (_pct(q['yours']), _pct(q['other']), other)
        lost = lambda q: '%s games %s' % ('More' if q['yours'] > q['other'] else 'Fewer', 'lost' if q['side'] == 'us' else 'won')
        for q in w['totals']:
            if q['clear'] and real(q) and abs(q['yours'] - q['other']) >= 0.1:
                put(q['side'], q['yours'] > q['other'], '**%s because of %s, in total**: %s' % (lost(q), names(q['side'], q['piece']), share(q)))
        for r in [r for r in rs if not mirror(r)][:4]:
            t = owned(r['side'], r['text'])
            t = '%s with only blanks left, all on goals' % ('in the race' if r['side'] == 'us' else 'in the race against %s' % opp) if r['kind'] == 'race' else 'because ' + t
            put(r['side'], r['yours'] > r['other'], '**%s %s**%s: %s' % (lost(r), t, _cause(r), share(r)))
        ly, lo = w['lead']['yours'], w['lead']['other']
        if min(ly[1], lo[1]) >= w['n'] / 4 and abs(ly[0] - lo[0]) >= 0.75:
            say = lambda v: 'level' if abs(v) < 0.25 else '%.1f turns %s' % (abs(v), 'ahead' if v > 0 else 'behind')
            put('op', ly[0] > lo[0], '**Reaching the endgame:** you get there %s after your move, %s after %s (games where both sides get there).'
                       % (say(ly[0]), say(lo[0]), other))
        ty, to = now['yours']['took'], now['other']['took']
        if ty != to:
            f = lambda ls: ' and '.join(['the ' + l for l in ls if l != 'x'] + [['a blank', '%d blanks' % ls.count('x')][ls.count('x') > 1]] * ('x' in ls)) or 'nothing'
            text = '**Captured by the move itself:** %s with your move, %s with %s.' % (f(ty), f(to), other)
            if len(ty) != len(to):
                put('op', len(ty) > len(to), text)
            else:
                notes.append(text)
        for l in sorted(set(now['yours']['walls']) | set(now['other']['walls'])):
            (sy, so), (ey, eo) = [[wall(k, l, c) for k in ('yours', 'other')] for c in ('sealed', 'extra')]
            n = names('op', l)
            if sy != so:
                p = next((p for p in w['pieces'] if p['side'] == 'op' and p['piece'] == l), None)
                side_ = 'yours' if sy > so else 'other'
                last = ' In the playouts it was sealed for %d+ turns in %s of games.' % (SEALED, _pct(p[side_]['sealed'])) if p and l != 'x' else ''
                put('op', sy > so, '**%s fully sealed** straight after %s, not after %s.%s'
                    % (cap(n), 'your move' if sy > so else other, other if sy > so else 'your move', last))
            elif abs(ey - eo) >= (2 if l == 'x' else 1):
                put('op', ey > eo, '**Walls in the way of %s**: %d extra steps straight after your move, %d after %s.' % (n, ey, eo, other))
        for p in w['pieces']:
            q = p['soon']
            if q['clear'] and abs(q['yours'] - q['other']) >= 0.1:
                put(p['side'], q['yours'] > q['other'], '**%s captured %s often %s**: %s of games after your move, %s after %s.'
                    % (cap(names(p['side'], p['piece'])) if p['piece'] != 'x' else 'One of %s blanks' % who[p['side']],
                       'more' if q['yours'] > q['other'] else 'less', "on %s's next turn" % opp if p['side'] == 'us' else 'on your next turn', _pct(q['yours']), _pct(q['other']), other))
        ps = sorted((p for p in w['pieces'] if abs(p['pts']) >= 0.05), key=lambda p: -abs(p['pts']))[:4]
        if ps:
            sg = 1 if w['gap'] >= 0 else -1
            notes.append('**Where the %.2f points come from:** %s.' % (abs(w['gap']), ', '.join(
                '%s left over %s often (%+.2f)' % (names(p['side'], p['piece']),
                    'more' if p['yours']['left'] > p['other']['left'] else 'less', sg * p['pts']) for p in ps)))
        top = ['### Why', '', 'Comparing your move with %s over %d games each, same dice. The net plays both sides afterwards, so later choices may not be yours.' % (other, w['n']), '']
        if not (costs if w['kind'] == 'worse' else gains):
            top += ['Nothing it does straight away, and no single loss reason, clearly explains the difference.', '']
        parts = [('What your move costs', costs), ('What your move gains', gains)]
        for h, ls in parts if w['kind'] == 'worse' else parts[::-1]:
            if ls:
                top += ['**%s**' % h, ''] + ['- ' + p for p in ls] + ['']
        top += [q for p in notes for q in (p, '')]
    top += right_after(w, mover)
    # Tables
    b = lambda t, c: '**%s**' % t if c else t
    head = lambda first: ['| %s | Your move | %s |' % (first, cap(other)), '|---|---|---|']
    tab = ['### How the games went', '', 'Shares are of all %d games. **Bold** = a clear difference. A shorter game leaves both sides less time in the endgame, so compare that row with the length. Captures, seals and extra steps here cover the whole game, including the net\'s later choices.' % w['n'], '']
    for s, h in (('us', 'Main reason you lost'), ('op', 'Main reason %s lost' % opp)):
        rows = [r for r in w['reasons'] if r['side'] == s and max(r['yours'], r['other']) >= 0.05]
        if rows:
            tab += head(h) + ['| %s%s | %s | %s |' % (cap(r['text']), _cause(r), b(_pct(r['yours']), r['clear']), b(_pct(r['other']), r['clear']))
                              for r in rows]
            tab += ['| *All losses because of the %s* | %s | %s |' % (q['piece'], b(_pct(q['yours']), q['clear']), b(_pct(q['other']), q['clear']))
                    for q in w['totals'] if q['side'] == s and max(q['yours'], q['other']) >= 0.05] + ['']
    tab += head('Endgame, captures, walls')
    tab.append('| Length of the game, in turns | %.1f | %.1f |' % (w['length']['yours'], w['length']['other']))
    for s in ('us', 'op'):
        q = w['reach'][s]
        if None not in q.values():
            tab.append('| %s: turns to reach the endgame, when reached | %.1f | %.1f |' % ('You' if s == 'us' else opp, q['yours'], q['other']))
        for f in w['facts']:
            if f['side'] == s and max(f['yours'], f['other']) >= 0.05:
                v = [_pct(f[k]) if f['unit'] == '%' else '%.1f' % f[k] for k in ('yours', 'other')]
                c = f['clear'] and f['name'] != SPENT      # depends on when the game ends: never flagged
                tab.append('| %s: %s | %s | %s |' % ('You' if s == 'us' else opp, f['name'][0].lower() + f['name'][1:], b(v[0], c), b(v[1], c)))
    tab += ['| Your lead into the endgame, in turns | %+.1f | %+.1f |' % (w['lead']['yours'][0], w['lead']['other'][0]), '']
    rows = [p for p in w['pieces'] if max(p[k][c] for k in ('yours', 'other') for c in ('left', 'sealed', 'extra', 'captured')) >= 0.05]
    if rows:
        tab += ['Each cell is your move / %s, per game.' % other, '',
                '| Piece | Left at the end | Of those, on a goal it can be saved from | Fully sealed %d+ turns | Average turns fully sealed | Extra steps from walls, per turn | Captured |' % SEALED,
                '|---|---|---|---|---|---|---|']
        for p in rows:
            y, o = p['yours'], p['other']
            t = lambda c, f='%.2f': '%s / %s' % (f % y[c], f % o[c])
            tab.append('| %s | %s | %s | %s | %s | %s | %s |' % (cap(names(p['side'], p['piece'])), b(t('left'), p['clear']), t('on_goal'), b(t('sealed'), p['clear_sealed']),
                       t('sealed_turns', '%.1f') if y['sealed'] or o['sealed'] else '-', b(t('extra', '%.1f'), p['clear_extra']), b(t('captured'), p['clear_captured'])))
        tab.append('')
    return top, tab
