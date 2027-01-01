import json,glob,collections,sys,random
R=[json.loads(l) for f in glob.glob(sys.argv[1]) for l in open(f)]
def show(n,R):
    if not R:return
    N=len(R);p=lambda a,x:100*sum(r[a]['res']==x for r in R)/N
    by=collections.defaultdict(list)
    for r in R:by[r['pos']].append(((r['new']['res']=='win')-(r['old']['res']=='win'),r['new']['m']-r['old']['m']))
    c=list(by.values());rnd=random.Random(1);bs=[]
    for _ in range(2000):
        s=[x for _ in c for x in rnd.choice(c)];bs.append((sum(x[0] for x in s)/len(s),sum(x[1] for x in s)/len(s)))
    q=lambda j:(lambda v:(round(v[50]*(100 if j==0 else 1),2),round(v[1949]*(100 if j==0 else 1),2)))(sorted(b[j] for b in bs))
    print(n,'N',N,'pos',len(c),'diverged',sum(r['div'] for r in R),*(f"{a}: win {p(a,'win'):.1f} draw {p(a,'draw'):.1f} loss {p(a,'loss'):.1f} |" for a in('old','new')),'dwin CI',q(0),'dpts',round(sum(r['new']['m']-r['old']['m'] for r in R)/N,3),'CI',q(1),'flips +',sum(x[0]>0 for v in c for x in v),'-',sum(x[0]<0 for v in c for x in v))
show('all',R)
for o in('agent','wait'):show(o,[r for r in R if r['opp']==o])
show('sealer',[r for r in R if r['sealed']])
print('cap',sum(r[a]['res']=='cap' for r in R for a in('new','old')))
