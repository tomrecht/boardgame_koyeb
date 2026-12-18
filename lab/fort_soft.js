/* Soft match draw value (owner, 2026-12-18): fortress / stall positions played
   to the end with a drawn game worth -X points to the side behind and +X to the
   other. Arms: 'plain' = both sides match-unaware (draw = 0), 'soft' = both use
   drawValue. Same dice per (pos, side, rep, X) in both arms.
     node lab/fort_soft.js positions.jsonl out.jsonl X [reps] [shard] [nShards] */
const fs = require('fs');
const { engineFrom } = require('./eg_common.js');
const { loadNet, choose } = require('./eg_net.js');
const A = require('../agent.js');
const [inp, outp] = process.argv.slice(2, 4);
const X = +process.argv[4], reps = +(process.argv[5] || 2);
const shard = +(process.argv[6] || 0), nShards = +(process.argv[7] || 1);
function rng(seed) {
    return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0;
        let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
        t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
        return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
(async () => {
    const rows = fs.readFileSync(inp, 'utf8').trim().split('\n').map(JSON.parse);
    const net = await loadNet('sum7');
    const out = fs.createWriteStream(outp, { flags: 'a' });
    let job = 0;
    for (let i = 0; i < rows.length; i++) for (const behind of ['white', 'black']) for (let k = 0; k < reps; k++) {
        if (job++ % nShards !== shard) continue;
        const r = rows[i];
        for (const arm of ['plain', 'soft']) {
            const rand = rng(Number.parseInt(r.game.slice(0, 8), 16) + 7919 * k + (behind === 'white' ? 0 : 104729));
            const e = engineFrom(net.sd, r.state);
            e.dice.forEach(d => { d.value = 1 + Math.floor(rand() * 6); d.used = false; });
            let res = null, turns = 0;
            for (; turns < 240; turns++) {
                const me = e.currentPlayer;
                const dv = arm === 'plain' ? null : (me === behind ? -X : X);
                const pair = await choose(net, e, { drawValue: dv });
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
            const signed = res.winner === behind ? res.margin : (res.winner === 'draw' || res.winner === 'cap') ? 0 : -res.margin;
            out.write(JSON.stringify({ pos: i, behind, k, X, arm, result: res.winner === 'draw' ? 'draw' : res.winner === 'cap' ? 'cap'
                : res.winner === behind ? 'win' : 'loss', margin: signed, by: res.by || null, turns }) + '\n');
        }
    }
    out.end();
})();
