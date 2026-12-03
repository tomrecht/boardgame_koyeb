import json, sys, os
sys.path.insert(0, os.getcwd())
import game, replay_games
cur = {}; orig = game.Board.switch_turn
def patched(self, *a, **k):
    tot = self.total_saved()
    if tot > cur['last']: cur['s'] = 0; cur['last'] = tot
    if self.both_in_midgame(): cur['s'] += 1
    cur['best'] = max(cur['best'], cur['s'])
    return orig(self, *a, **k)
game.Board.switch_turn = patched; replay_games.Board.switch_turn = patched
lay = sys.argv[1]; out = []
seen = set()
for p in sys.argv[2:]:
    rec = json.load(open(p))
    if rec['id'] in seen or not rec.get('completed') or (rec.get('layout') or 'original') != lay: continue
    seen.add(rec['id'])
    cur.update(s=0, last=0, best=0)
    ok, _ = replay_games.replay(rec)
    if ok: out.append(dict(id=rec['id'][:8], model=rec['model'], at=rec['at'], best=cur['best'], res=rec['result']))
json.dump(out, open(f'{os.environ["S"]}/streak_{lay}.json', 'w'))
print(lay, len(out))
