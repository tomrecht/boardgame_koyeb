"""Which seals count (2026-12-18): any sealed piece, a sealed piece that is its
owner's LAST unsaved piece, or its owner's last piece OFF A GOAL, or ALL of a side's unsaved pieces sealed
(rack empty), (every other
unsaved piece of that side on a goal; rack pieces count as off a goal). Each
with today's clock (6 rounds, a qualifying seal at the moment of calling) and
the 'start' clock (a qualifying seal starts it, only a save stops it).
    python3 seal_last.py <layout> games.json out.json   (train-features-v2 cwd)"""
import json, sys, os
sys.path.insert(0, os.getcwd())
import game, replay_games
lay = sys.argv[1]; recs = json.load(open(sys.argv[2])); out = []
orig = game.Board.switch_turn
trace = []


def kinds(b):
    b._distance_cache.clear(); b._blocked_key_cache.clear()
    k = {'any': False, 'last': False, 'lastfield': False, 'all': False}
    for side in ('white', 'black'):
        uns = 12 - len(b.white_saved if side == 'white' else b.black_saved)
        rack = len(b.white_unentered if side == 'white' else b.black_unentered)
        if uns and not rack and all(b.piece_sealed(q) for q in b.pieces
                                    if q.player == side and q.tile is not None):
            k['all'] = True
    for p in b.pieces:
        if not b.piece_sealed(p):
            continue
        k['any'] = True
        own = [q for q in b.pieces if q.player == p.player]
        unsaved = 12 - len(b.white_saved if p.player == 'white' else b.black_saved)
        if unsaved == 1:
            k['last'] = True
        rack = len(b.white_unentered if p.player == 'white' else b.black_unentered)
        off = [q for q in own if q.tile is not None and q.tile.type != 'goal']
        if rack == 0 and len(off) == 1:
            k['lastfield'] = True
    return k


def patched(self, *a, **k):
    r = orig(self, *a, **k)
    trace.append((self.no_save_turns, self.total_saved(), kinds(self)))
    return r
game.Board.switch_turn = patched; replay_games.Board.switch_turn = patched


def first(tr, kind, clock):
    started, n0, last_saved = False, 0, 0
    for t, (n, saved, ks) in enumerate(tr, 1):
        if saved > last_saved:
            started = False
        last_saved = saved
        if clock == 'today':
            ok = n >= 6 and ks[kind]
        else:
            if not started and ks[kind]:
                started, n0 = True, n
            ok = started and n - n0 >= 6
        if ok or n >= 15:
            return t
    return None


bad = 0
for rec in recs:
    if not rec.get('completed') or (rec.get('layout') or 'original') != lay:
        continue
    trace.clear()
    try:
        ok, _ = replay_games.replay(rec)
    except Exception:
        ok = False
    if not ok:
        bad += 1; continue
    res = rec['result']['winner'] if isinstance(rec.get('result'), dict) else rec.get('result')
    row = dict(id=rec['id'][:8], res=res, turns=len(rec['turns']))
    for kind in ('any', 'last', 'lastfield', 'all'):
        for clock in ('today', 'start'):
            row[kind + '_' + clock] = first(trace, kind, clock)
    out.append(row)
json.dump(out, open(sys.argv[3], 'w'))
print(lay, 'replayed', len(out), 'diverged', bad)
