"""Three versions of the seal draw rule on owner's games (2026-12-18).
At every turn boundary of each replayed game: the no-save round count n, the
total saved, and whether any piece is sealed. Then, per rule, the first turn a
draw would be callable:
  today  n >= 6 and a piece sealed NOW, or n >= 15
  reset  a seal clock that counts only rounds ending with a piece sealed; a
         round without one (or a save) resets it; callable at 6, or n >= 15
  reset5 as reset, callable at 5
  start  a clock that STARTS at the first boundary with a piece sealed after the
         last save and then counts every round until a save; callable at 6, or
         n >= 15
Run from a train-features-v2 checkout (GOAL_LAYOUT for the layout):
    python3 seal_variants.py <layout> games.json out.json"""
import json, sys, os
sys.path.insert(0, os.getcwd())
import game, replay_games
lay = sys.argv[1]; recs = json.load(open(sys.argv[2])); out = []
orig = game.Board.switch_turn
trace = []
def patched(self, *a, **k):
    r = orig(self, *a, **k)
    trace.append((self.no_save_turns, self.total_saved(), bool(self.any_sealed())))
    return r
game.Board.switch_turn = patched; replay_games.Board.switch_turn = patched


def first_callable(tr, rule):
    clock, started, n_start, last_n, last_saved = 0, False, 0, 0, 0
    for t, (n, saved, sealed) in enumerate(tr, 1):
        if saved > last_saved:
            clock, started = 0, False
        new_round = n > last_n
        if rule == 'reset':
            if new_round:
                clock = clock + 1 if sealed else 0
            ok = clock >= 6
        elif rule == 'reset5':
            if new_round:
                clock = clock + 1 if sealed else 0
            ok = clock >= 5
        elif rule == 'start':
            if not started and sealed:
                started, n_start = True, n
            ok = started and n - n_start >= 6
        else:
            ok = n >= 6 and sealed
        last_n, last_saved = n, saved
        if ok or n >= 15:
            return t, (not ok), sealed
    return None, False, False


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
    row = dict(id=rec['id'][:8], at=rec['at'][:10], res=res, turns=len(rec['turns']),
               maxn=max([x[0] for x in trace] or [0]))
    for rule in ('today', 'reset', 'start', 'reset5'):
        t, back, sealed_now = first_callable(trace, rule)
        row[rule] = t; row[rule + '_back'] = back; row[rule + '_sealed'] = sealed_now
    out.append(row)
json.dump(out, open(sys.argv[3], 'w'))
print(lay, 'replayed', len(out), 'diverged', bad)
