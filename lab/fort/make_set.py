# Builds sealed_sum7.jsonl. Run from a train-features-v2 checkout, GOAL_LAYOUT=sum7:
#   python3 make_set.py games.jsonl out.jsonl <shard> <nShards>
# turn starts with the stalemate clock at 2-5, sum7 games, one per game and clock value
import json,sys,os
sys.path.insert(0,os.getcwd())
import game, replay_games
from dump_engine_fixture import state
src,out,sh,n=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
games=[json.loads(l) for l in open(src) if l.strip()]
games=[g for g in games if g.get('layout')=='sum7' and not g['id'].startswith('8b0b5a36')]
seen=set(); games=[g for g in games if not(g['id'] in seen or seen.add(g['id']))]
orig=game.Board.switch_turn; cur={}
def sw(self,*a,**k):
    r=orig(self,*a,**k)
    if self.seal_start>=0:
        c=self.no_save_turns-self.seal_start
        if 2<=c<=5 and c not in cur['got']:
            cur['got'].add(c); s=state(self)
            s['no_save_turns']=self.no_save_turns; s['seal_start']=self.seal_start
            for h in('half_turns','_half_turns'):
                if hasattr(self,h): s['half_turns']=getattr(self,h)
            s['last_total_saved']=len(self.white_saved)+len(self.black_saved)
            s.pop('draw_callable',None)
            seal=[c2 for c2 in('white','black') if any(p.player==c2 and self.piece_sealed(p) for p in self.pieces)]
            cur['rows'].append(dict(game=cur['id'][:8],n=c,sealed=seal,state=s))
    return r
game.Board.switch_turn=sw; replay_games.Board.switch_turn=sw
bad=0
with open(out,'w') as f:
    for i,g in enumerate(games):
        if i%n!=sh: continue
        cur.update(id=g['id'],got=set(),rows=[]); ok,msg=replay_games.replay(g)
        if not ok: bad+=1; continue
        for r in cur['rows']: f.write(json.dumps(r)+'\n')
print('games',len(games),'bad',bad)
