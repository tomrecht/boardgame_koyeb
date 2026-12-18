import json, sys, os
sys.path.insert(0, os.getcwd())
import game, replay_games
lay = sys.argv[1]; recs = json.load(open(sys.argv[2])); out = []
orig = game.Board.switch_turn
cur = {}
def patched(self, *a, **k):
    r = orig(self, *a, **k)
    n = self.no_save_turns
    cur['t'] += 1
    cur['maxn'] = max(cur['maxn'], n)
    if n >= 6 and cur['old'] is None: cur['old'] = cur['t']
    if n >= 6:
        sealed = self.any_sealed()
        if sealed and cur['new'] is None: cur['new'] = cur['t']
        if n >= 15 and cur['new'] is None: cur['new'] = cur['t']; cur['backstop'] = True
    return r
game.Board.switch_turn = patched; replay_games.Board.switch_turn = patched
bad = 0
for rec in recs:
    if not rec.get('completed') or (rec.get('layout') or 'original') != lay: continue
    cur.update(t=0, maxn=0, old=None, new=None, backstop=False)
    try: ok, _ = replay_games.replay(rec)
    except Exception as e: ok = False
    if not ok: bad += 1; continue
    w = rec['result']['winner'] if isinstance(rec.get('result'), dict) else rec.get('result')
    out.append(dict(id=rec['id'][:8], at=rec['at'][:10], res=w, turns=len(rec['turns']), maxn=cur['maxn'],
                    old=cur['old'], new=cur['new'], backstop=cur['backstop'],
                    human=('white' if not rec['whiteIsAI'] else 'black') if rec['whiteIsAI'] != rec['blackIsAI'] else 'both' if not rec['whiteIsAI'] else 'none'))
json.dump(out, open(sys.argv[3], 'w'))
print(lay, 'replayed', len(out), 'diverged', bad)
