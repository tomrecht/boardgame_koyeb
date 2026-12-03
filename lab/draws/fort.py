import json, sys, os, copy
sys.path.insert(0, os.getcwd())
import game, replay_games
INF = float('inf')
cur = {}
orig_switch = game.Board.switch_turn
def sealed(b, side):
    un = [p for p in b.pieces if p.player == side and p.tile is not None]
    rack = b.white_unentered if side == 'white' else b.black_unentered
    if rack or not un or any(p.tile.type == 'goal' for p in un): return False
    b._distance_cache.clear(); b._blocked_key_cache.clear()
    return all(b.shortest_route_to_goal(p) == INF for p in un)
def patched(self, *a, **k):
    rec = cur['rec']; t = cur['t']; cur['t'] += 1
    turn = rec['turns'][t]
    hs = 'white' if not rec['whiteIsAI'] else 'black'
    cs = 'black' if hs == 'white' else 'white'
    if sealed(self, hs) or t >= len(rec['turns']) - 1:
        un = lambda s: sum(1 for p in self.pieces if p.player == s and p.tile is not None)
        info = dict(t=t + 1, mover=turn['p'], d=turn['d'], m=turn['m'], nosave=self.no_save_turns,
                    you=un(hs), cpu=un(cs))
        if turn['p'] == hs[0] and not any(m.startswith('o') for m in turn['m']):
            # would one block-save (on the dice of this turn, before any move) open a route?
            pass
        cur['log'].append(info)
    r = orig_switch(self, *a, **k)
    return r
game.Board.switch_turn = patched; replay_games.Board.switch_turn = patched
for path in sys.argv[1:]:
    rec = json.load(open(path)); cur.update(rec=rec, t=0, log=[])
    ok, msg = replay_games.replay(rec)
    hs = 'white' if not rec['whiteIsAI'] else 'black'
    print('==', rec['id'][:8], 'game', rec['match']['gameIndex'] + 1, 'replay', ok, 'you are', hs, 'result', rec['result'])
    L = cur['log']
    first = L[0]
    print(f"  sealed from turn {first['t']} (you {first['you']} pieces, computer {first['cpu']}); last turn {L[-1]['t']}, no-save rounds at end {L[-1]['nosave']}")
    cpu_turns = [x for x in L if x['mover'] != hs[0]]
    passes = sum(1 for x in cpu_turns if not x['m'])
    print(f"  computer turns while you were sealed: {len(cpu_turns)}, passed {passes}, moved: {[x['m'] for x in cpu_turns if x['m']]}")
    yt = [x for x in L if x['mover'] == hs[0]]
    print(f"  your turns: {len(yt)}, your moves: {[x['m'] for x in yt if x['m']]}")
    print(f"  no-save count along the way: {[x['nosave'] for x in L]}")
