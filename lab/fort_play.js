/* ROADMAP D step 1: fortress / stall test set, match draw stake.
     node lab/fort_play.js positions.jsonl out.jsonl [reps=4] [shard=0] [nShards=1] [arms=plain,rule]
   Each position (engine state from fort_dump.py) is played to the end by the
   app's agent with the shipped net, once per side as the side BEHIND in the match
   (a drawn game loses it the match: drawStake -1) against an opponent for whom a
   draw wins the match (+1: calls one as soon as it can). Arms: 'plain' = the
   behind side is match-unaware (stake 0); 'rule' = today's heuristic (stake -1).
   Same dice seed per (position, side, rep) in every arm. */
const fs = require('fs');
const { engineFrom } = require('./eg_common.js');
const { loadNet, choose } = require('./eg_net.js');
const A = require('../agent.js');

const [inp, outp] = process.argv.slice(2, 4);
const reps = +(process.argv[4] || 4), shard = +(process.argv[5] || 0), nShards = +(process.argv[6] || 1);
const arms = (process.argv[7] || 'plain,rule').split(',');
function rng(seed) {
    return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0;
        let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
        t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
        return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
const STAKE = { plain: -0, rule: -1, head: -1 };
const THRESH = +(process.env.HEAD_THRESH || 0.01);
const { W } = require('./eg_net.js');

/* Arm 'head' (NET_ONNX = a two-output file): today's rule, then among the
   ranked pairs the one with the highest P(win) by the outcome head, if it beats
   the rule's own pick by more than THRESH. Behind in the match's last game, a
   win is all that counts (a draw or any loss loses the match). */
async function headChoose(net, e, plain) {
    const player = e.currentPlayer;
    const ranked = await A.selectMovePair(e, W, e.getValidMoves(), player, {
        difficulty: 1.0, snapshot: (eng) => eng.snapshot(), returnScores: true, drawStake: -1,
        score: async (snaps) => net.score(snaps, player) });
    if (!Array.isArray(ranked) || ranked.length < 2 || !ranked[0].pair) return plain;
    const key = (p) => JSON.stringify(A.dedupeSavePair(p));
    const snaps = [], idx = [], E = ranked.map(r => r.score === Infinity ? 1 : null);
    ranked.forEach((r, i) => {
        if (E[i] !== null || r.pair.some(A.isDraw)) return;
        const root = e.moves.length;
        for (const m of r.pair) if (!A.isPass(m)) e.applyMove(m, false);
        snaps.push(e.snapshot()); idx.push(i);
        while (e.moves.length > root) e.undoLastMove();
    });
    const P = snaps.length ? await net.outcome(snaps, player) : [];
    idx.forEach((i, j) => { let w = 0; for (let k = 13; k < 25; k++) w += P[j][k]; E[i] = w; });
    const pi = ranked.findIndex(r => key(r.pair) === key(plain));
    let bi = -1;
    E.forEach((v, i) => { if (v !== null && (bi < 0 || v > E[bi])) bi = i; });
    if (bi < 0 || (pi >= 0 && E[pi] !== null && !(E[bi] > E[pi] + THRESH))) return plain;
    return A.dedupeSavePair(ranked[bi].pair);
}

(async () => {
    const rows = fs.readFileSync(inp, 'utf8').trim().split('\n').map(JSON.parse);
    const net = await loadNet('sum7');
    const done = new Set();                 // resume: (pos, side, rep, arm) already written
    if (fs.existsSync(outp)) for (const l of fs.readFileSync(outp, 'utf8').split('\n')) {
        try { const x = JSON.parse(l); done.add([x.pos, x.behind, x.k, x.arm].join(':')); } catch (e) { /* partial line */ }
    }
    const out = fs.createWriteStream(outp, { flags: 'a' });
    let job = 0;
    for (let i = 0; i < rows.length; i++) for (const behind of ['white', 'black']) for (let k = 0; k < reps; k++) {
        if (job++ % nShards !== shard) continue;
        const r = rows[i];
        for (const arm of arms) {
            if (done.has([i, behind, k, arm].join(':'))) continue;
            const rand = rng(Number.parseInt(r.game.slice(0, 8), 16) + 7919 * k + (behind === 'white' ? 0 : 104729));
            const e = engineFrom(net.sd, r.state);
            e.dice.forEach(d => { d.value = 1 + Math.floor(rand() * 6); d.used = false; });
            let res = null, callableSeen = false, turns = 0;
            for (; turns < 240; turns++) {
                const me = e.currentPlayer;
                if (e.drawCallable && me !== behind) callableSeen = true;
                const stake = me === behind ? STAKE[arm] : 1;
                let pair = await choose(net, e, { drawStake: stake });
                if (arm === 'head' && me === behind && pair) pair = await headChoose(net, e, pair);
                if (pair) {
                    if (pair.some(A.isDraw)) { res = { winner: 'draw', margin: 0, by: me }; break; }
                    for (const m of pair) if (!A.isPass(m)) e.applyMove(m, false);
                }
                const [w, mg] = e.checkGameOver();
                if (w) { res = { winner: w, margin: mg }; break; }
                e.updateNoSaveCounter();
                e.switchTurn();
                e.stages.white = e.getGameStage('white'); e.stages.black = e.getGameStage('black');
                e.dice.forEach(d => { d.value = 1 + Math.floor(rand() * 6); d.used = false; });
            }
            if (!res) res = { winner: 'cap', margin: 0 };
            const signed = res.winner === behind ? res.margin : res.winner === 'draw' || res.winner === 'cap' ? 0 : -res.margin;
            out.write(JSON.stringify({ pos: i, game: r.game.slice(0, 8), n0: r.n, behind, k, arm,
                result: res.winner === 'draw' ? 'draw' : res.winner === 'cap' ? 'cap' : res.winner === behind ? 'win' : 'loss',
                margin: signed, turns, callableSeen }) + '\n');
        }
    }
    out.end();
})();
