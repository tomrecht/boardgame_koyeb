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
const STAKE = { plain: -0, rule: -1 };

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
                const pair = await choose(net, e, { drawStake: stake });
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
