"""Analyse lab/match/spread_test.js output: do near-equal moves differ in risk?
    python3 lab/match/spread_analyze.py merged.out
Per position, the 3 candidates' playouts share dice (playout j, same seed), so
differences between candidates are paired. For each pair of candidates (a, b):
  - mean margin difference, and the spread (sd) difference;
  - whether the sd difference is beyond sampling noise (bootstrap over playouts);
  - P(win) difference beyond what the mean difference predicts.
Reported for all pairs and for NEAR-EQUAL pairs (playout means within 0.5 pts)."""
import json, sys, random, statistics as st

random.seed(1)
rows = []
for line in open(sys.argv[1]):
    line = line.strip()
    if not line or not line.startswith('{'): continue
    r = json.loads(line)
    if 'm' in r: rows.append(r)
print('positions', len(rows), 'playouts per move', len(rows[0]['m'][0]) if rows else 0)

def sd(x): return st.pstdev(x)
def pwin(x): return sum(v > 0 for v in x) / len(x)

pairs = []
for r in rows:
    m = r['m']
    for a in range(len(m)):
        for b in range(a + 1, len(m)):
            x, y = m[a], m[b]; n = len(x)
            dmean = st.mean(x) - st.mean(y)
            dsd = sd(x) - sd(y)
            # paired bootstrap of the sd difference
            bs = []
            for _ in range(400):
                idx = [random.randrange(n) for _ in range(n)]
                bs.append(sd([x[i] for i in idx]) - sd([y[i] for i in idx]))
            bs.sort()
            lo, hi = bs[10], bs[389]          # 95%
            pairs.append(dict(stage=r['stages'], turn=r['turn'], dmean=dmean, dsd=dsd, sig=(lo > 0 or hi < 0),
                              sda=sd(x), sdb=sd(y), dwin=pwin(x) - pwin(y), vgap=r['v'][a] - r['v'][b]))

def report(name, ps):
    if not ps: print(name, 'none'); return
    n = len(ps)
    absd = [abs(p['dsd']) for p in ps]
    print(f"\n{name}: {n} move pairs")
    print(f"  spread (sd) of a move's final margin: median {st.median([p['sda'] for p in ps] + [p['sdb'] for p in ps]):.2f} pts")
    print(f"  |sd difference| between the two moves: median {st.median(absd):.2f}, mean {st.mean(absd):.2f}, 90th pct {sorted(absd)[int(.9 * n)]:.2f}")
    print(f"  sd difference beyond sampling noise (95%): {sum(p['sig'] for p in ps)} of {n} (chance alone ~{0.05 * n:.0f})")
    # does the riskier move win more or less often than its mean says?
    lean = [p for p in ps if p['sig']]
    if lean:
        print(f"  among those: median |sd diff| {st.median([abs(p['dsd']) for p in lean]):.2f}, "
              f"mean |win% diff| {100 * st.mean([abs(p['dwin']) for p in lean]):.1f} pts at mean |margin diff| {st.mean([abs(p['dmean']) for p in lean]):.2f}")

report('ALL', pairs)
near = [p for p in pairs if abs(p['dmean']) < 0.5]
report('NEAR-EQUAL (playout means within 0.5 pts)', near)
for stg in ('opening', 'midgame', 'endgame'):
    report(f'NEAR-EQUAL, a side in stage {stg}', [p for p in near if stg in p['stage'].values()])
