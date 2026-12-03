import json, sys, os
sys.path.insert(0, os.getcwd())
import game, replay_games
INF = float('inf'); K = 12
cur = {}; orig = game.Board.switch_turn
def sealed(b, side):
    un = [p for p in b.pieces if p.player == side and p.tile is not None]
    rack = b.white_unentered if side == 'white' else b.black_unentered
    b._distance_cache.clear(); b._blocked_key_cache.clear()
    return any(p.tile.type != 'goal' and b.shortest_route_to_goal(p) == INF for p in un)
def patched(self, *a, **k):
    tot = self.total_saved()
    if tot > cur['last']: cur['s'] = 0; cur['last'] = tot
    if self.both_in_midgame(): cur['s'] += 1
    if cur['s'] == K:
        un = lambda s: sum(1 for p in self.pieces if p.player == s and p.tile is not None)
        cur['hits'].append(dict(t=cur['t'], seal=[s for s in ('white','black') if sealed(self, s)],
                                w=un('white'), b=un('black'), ws=self.saved_count('white') if hasattr(self,'saved_count') else None))
    cur['t'] += 1
    return orig(self, *a, **k)
game.Board.switch_turn = patched; replay_games.Board.switch_turn = patched
lay = sys.argv[1]; out = []; seen = set()
for p in sys.argv[2:]:
    rec = json.load(open(p))
    if rec['id'] in seen or not rec.get('completed') or (rec.get('layout') or 'original') != lay: continue
    seen.add(rec['id'])
    cur.update(s=0, last=0, t=0, hits=[])
    ok, _ = replay_games.replay(rec)
    if ok: out.append(dict(id=rec['id'][:8], model=rec['model'], hits=cur['hits'], res=rec['result'],
                           human='white' if not rec['whiteIsAI'] else 'black'))
json.dump(out, open(f'{os.environ["S"]}/c6any_{lay}.json', 'w')); print(lay, len(out))
