"""Step 2 of ROADMAP D: fit the outcome head on a FROZEN trunk.

Input: outcome_selfplay.py's jsonl (.gz ok). Each record is an afterstate with
labels dc (the game ended in a callable draw) and m (final margin, mover's view,
when it did not). Target class = m + 12, or 25 for a draw: one 26-way softmax
holds P(draw) and the margin distribution without one.
The trunk (every layer of the net up to its readout) is frozen; its readout INPUT
is cached per record and a small head is fitted on it.

    cd <train-features-v2 checkout> && GOAL_LAYOUT=sum7 \\
      python3 <this file> embed <net.pt> data.jsonl[.gz] emb.pt
    python3 <this file> fit emb.pt head.pt      (prints held-out metrics)
Split by game family (a branch goes with its parent), 80/20 by seed hash."""
import gzip, json, math, os, sys
sys.path.insert(0, os.getcwd())


def _open(p):
    return gzip.open(p, 'rt') if p.endswith('.gz') else open(p)


def embed(net, data, out):
    import base64, numpy as np, torch
    from game import Board
    from agent_gnn import GNNAgent
    ag = GNNAgent(weights_path=net)
    model = getattr(ag.model, 'model', None)
    model = model if hasattr(model, 'readout') else None
    if model is None:
        from network import model_from_state
        model = model_from_state(torch.load(net, map_location='cpu'))
    grab = {}
    h = model.readout.register_forward_hook(lambda mod, i, o: grab.__setitem__('x', i[0].detach()))
    X, Y, META = [], [], []
    n = 0
    for line in _open(data):
        g = json.loads(line)
        fam = g.get('br', g['seed'])
        for r in g['recs']:
            if r['m'] is None and not r['dc']:
                continue                      # turn cap: no label
            if r.get('e'):                    # stored by outcome_selfplay.py
                X.append(torch.from_numpy(np.frombuffer(base64.b64decode(r['e']), dtype=np.float16).astype(np.float32)))
            else:
                b = Board()
                b.update_state(r['x'])
                p = 'white' if r['p'] == 'w' else 'black'
                with torch.no_grad():
                    model(ag._encode_after(b, p))
                X.append(grab['x'].reshape(-1).float())
            Y.append(25 if r['dc'] else int(r['m']) + 12)
            META.append([fam, r['n'], int(r['sl']), r['v'], int(r['dc']), 0 if r['m'] is None else r['m']])
            n += 1
        if n and n % 5000 < len(g['recs']):
            print(n, 'records', flush=True)
    h.remove()
    torch.save({'X': torch.stack(X), 'Y': torch.tensor(Y), 'META': torch.tensor(META, dtype=torch.float64)}, out)
    print('embedded', n)


def fit(emb, out, hidden=int(os.environ.get('HIDDEN', '64')), epochs=int(os.environ.get('EPOCHS', '40'))):
    import torch, torch.nn as nn
    d = torch.load(emb)
    X, Y, M = d['X'], d['Y'], d['META']
    fam = M[:, 0].long()
    test = (fam * 2654435761 % 1000) < 200
    mu, sd = X[~test].mean(0), X[~test].std(0) + 1e-6
    Xn = (X - mu) / sd
    head = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, 26)) if hidden else nn.Linear(X.shape[1], 26)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    tr = (~test).nonzero().squeeze(1)
    for ep in range(epochs):
        perm = tr[torch.randperm(len(tr))]
        for i in range(0, len(perm), 512):
            idx = perm[i:i + 512]
            loss = nn.functional.cross_entropy(head(Xn[idx]), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    head.eval()
    with torch.no_grad():
        P = torch.softmax(head(Xn[test]), 1)
    Yt, Mt = Y[test], M[test]
    report(P, Yt, Mt, Y[~test], M[~test])
    torch.save({'head': head.state_dict(), 'mu': mu, 'sd': sd, 'hidden': hidden}, out)


def report(P, Yt, Mt, Ytr, Mtr):
    import torch
    nll = -torch.log(P[torch.arange(len(Yt)), Yt] + 1e-12).mean().item()
    prior = torch.bincount(Ytr, minlength=26).double() + 0.5
    prior /= prior.sum()
    nll0 = -torch.log(prior[Yt]).mean().item()
    pdc = P[:, 25].double()
    dc = Mt[:, 4]
    # lookup baseline for P(dc): by (no-save rounds, sealed)
    key = lambda M: (M[:, 1].clamp(max=15) * 2 + M[:, 2]).long()
    kt, ktr = key(Mt), key(Mtr)
    tab = torch.zeros(40, dtype=torch.float64)
    for k in range(40):
        s = ktr == k
        tab[k] = (Mtr[s, 4].sum() + 0.5) / (s.sum() + 1) if s.any() else Mtr[:, 4].mean()
    plk = tab[kt]
    brier = lambda p: ((p - dc) ** 2).mean().item()
    ll = lambda p: -(dc * torch.log(p.clamp(1e-9)) + (1 - dc) * torch.log((1 - p).clamp(1e-9))).mean().item()
    print(f'held out {len(Yt)}: 26-class NLL {nll:.3f} (class prior {nll0:.3f})')
    print(f'P(dc): base rate {dc.mean():.4f}; head Brier {brier(pdc):.5f} LL {ll(pdc):.4f}; '
          f'lookup(n,seal) Brier {brier(plk):.5f} LL {ll(plk):.4f}')
    # margin given no-dc vs the net's own value as a Gaussian
    nod = dc == 0
    pm = P[nod][:, :25].double(); pm = pm / pm.sum(1, keepdim=True)
    m = Mt[nod, 5].long() + 12
    nllm = -torch.log(pm[torch.arange(len(m)), m] + 1e-12).mean().item()
    v = Mt[nod, 3]
    res = (Mtr[Mtr[:, 4] == 0, 5] - Mtr[Mtr[:, 4] == 0, 3])
    s = res.std().item()
    grid = torch.arange(-12, 13, dtype=torch.float64)
    G = torch.exp(-0.5 * ((grid[None, :] - v[:, None]) / s) ** 2); G[:, 12] = 1e-9; G /= G.sum(1, keepdim=True)
    nllg = -torch.log(G[torch.arange(len(m)), m] + 1e-12).mean().item()
    em = (pm * grid).sum(1)
    print(f'margin | no dc ({nod.sum().item()}): head NLL {nllm:.3f}, net value as Gaussian (sd {s:.2f}) {nllg:.3f}; '
          f'corr(head mean, m) {torch.corrcoef(torch.stack([em, Mt[nod,5]]))[0,1]:.3f}, '
          f'corr(v, m) {torch.corrcoef(torch.stack([v, Mt[nod,5]]))[0,1]:.3f}')
    stall = (Mt[:, 2] == 1) & (Mt[:, 1] >= 2)
    if stall.any():
        print(f'stalls (sealed, n>=2: {stall.sum().item()}): dc rate {dc[stall].mean():.3f}; head Brier '
              f'{((pdc[stall]-dc[stall])**2).mean():.4f} lookup {((plk[stall]-dc[stall])**2).mean():.4f}')


if __name__ == '__main__':
    if sys.argv[1] == 'embed':
        embed(*sys.argv[2:5])
    else:
        fit(*sys.argv[2:4])
