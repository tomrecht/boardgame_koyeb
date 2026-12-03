import json, sys, os
sys.path.insert(0, os.getcwd())
import game, replay_games
out = []
cur = {}
orig_switch = game.Board.switch_turn
def patched(self, *a, **k):
    rec = cur['rec']; t = cur['t']; cur['t'] += 1
    for side in ('white', 'black'):
        unsaved = [p for p in self.pieces if p.player == side and p.tile is not None]
        rack = self.white_unentered if side == 'white' else self.black_unentered
        if rack or not unsaved: continue
        if any(p.tile.type == 'goal' for p in unsaved): continue
        if all(self.shortest_route_to_goal(p) == float('inf') for p in unsaved):
            opp = 'black' if side == 'white' else 'white'
            oppn = sum(1 for p in self.pieces if p.player == opp and p.tile is not None) + \
                   len(self.black_unentered if opp == 'black' else self.white_unentered)
            human = (side == 'white' and not rec['whiteIsAI']) or (side == 'black' and not rec['blackIsAI'])
            out.append(dict(id=rec['id'][:8], model=rec['model'], layout=rec.get('layout') or 'original',
                            turn=t, side=side, human=human, mine=len(unsaved), opp=oppn,
                            res=rec.get('result')))
    return orig_switch(self, *a, **k)
game.Board.switch_turn = patched
replay_games.Board.switch_turn = patched
ok = bad = 0
for path in sys.argv[2:]:
    rec = json.load(open(path))
    if not rec.get('completed'): continue
    if (rec.get('layout') or 'original') != sys.argv[1]: continue
    cur['rec'] = rec; cur['t'] = 0
    good, msg = replay_games.replay(rec)
    ok += good; bad += not good
json.dump(dict(ok=ok, bad=bad, hits=out), open(f'/tmp/claude-0/-home-user/f3a03d5a-2e35-53e6-a70c-45a8c05cf513/scratchpad/seal_{sys.argv[1]}.json', 'w'))
print(sys.argv[1], 'replayed ok', ok, 'diverged', bad, 'sealed turns', len(out))
