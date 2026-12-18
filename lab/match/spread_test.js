/* Do near-equal moves differ in RISK? (owner, 2026-12-18)
 * Positions from computer-vs-computer games (the app's agent, shipped net for the
 * layout, full strength), at a random turn. At each: roll, take the agent's top
 * 3 candidate pairs with distinct resulting positions (returnScores), and play
 * each out to the end PLAYS times, the same dice for all three in playout j
 * (common random numbers), so the spreads are compared on equal luck.
 *     ORT_NODE=<dir> node lab/match/spread_test.js <layout> out.jsonl <positions> <seed> [plays=64]
 * One line per position: {seed, turn, stages, unsaved, v: [shallow score, pts], m: [[margins from the mover's view]]}. */
const fs = require('fs');
const path = require('path');
const { ROOT, staticFor } = require('../eg_common.js');
const { Engine } = require(path.join(ROOT, 'engine.js'));
const A = require(path.join(ROOT, 'agent.js'));
const { loadNet, W } = require('../eg_net.js');

const [layout = 'sum7', outp, nStr, baseStr, playsStr = '64'] = process.argv.slice(2);
const N = +nStr, BASE = +baseStr, PLAYS = +playsStr, MAX_TURNS = 300;

function rng(seed) {            // mulberry32
    return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0;
        let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
        t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
        return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
function toState(e) {
    const occupancy = {};
    for (let i = 0; i < e.occ.length; i++) if (e.occ[i].length) occupancy[String(i)] = e.occ[i].map(p => [p.player, p.number]);
    const nums = (k) => e.racks[k].map(p => p.number);
    return { racks: { white_unentered: nums('white_unentered'), white_saved: nums('white_saved'),
                      black_unentered: nums('black_unentered'), black_saved: nums('black_saved') },
             occupancy, dice: e.dice.map(d => [d.value, !!d.used]), current_player: e.currentPlayer,
             stages: Object.assign({}, e.stages), first_move: null, no_save_turns: e.noSaveTurns || 0,
             half_turns: e.halfTurns || 0, seal_start: e.sealStart, last_total_saved: e.lastTotalSaved };
}
const unsaved = (e, p) => 12 - e.racks[p + '_saved'].length;
const apply = (e, pair) => { if (pair) for (const m of pair) if (!A.isPass(m) && !A.isDraw(m)) e.applyMove(m, false); };
const roll = (e, R) => { e.dice = [{ value: 1 + Math.floor(R() * 6), used: false }, { value: 1 + Math.floor(R() * 6), used: false }]; e.firstMove = null; };
const stageNow = (e) => { e.stages.white = e.getGameStage('white'); e.stages.black = e.getGameStage('black'); };

async function choose(net, e, opts = {}) {
    const player = e.currentPlayer, moves = e.getValidMoves();
    if (!moves.length) return null;
    return A.selectMovePair(e, W, moves, player, Object.assign({ difficulty: 1.0, snapshot: (eng) => eng.snapshot(),
        score: async (snaps) => net.score(snaps, player) }, opts));
}

/* Play on from e (turn just ended by the mover) to the end; margin from `me`'s view. */
async function playOut(net, e, me, R) {
    for (let t = 0; t < MAX_TURNS; t++) {
        let [w, s] = e.checkGameOver();
        if (w) return w === me ? s : -s;
        e.updateNoSaveCounter(); e.switchTurn(); stageNow(e); roll(e, R);
        const pair = await choose(net, e);
        if (pair && pair.some(A.isDraw)) return 0;
        apply(e, pair);
    }
    return 0;
}

(async () => {
    const net = await loadNet(layout);
    const sd = staticFor(layout);
    const done = new Set();
    if (fs.existsSync(outp)) for (const l of fs.readFileSync(outp, 'utf8').split('\n')) if (l) done.add(JSON.parse(l).seed);
    for (let i = 0; i < N; i++) {
        const seed = BASE + i;
        if (done.has(seed)) continue;
        const t0 = Date.now(), R = rng(seed);
        const order = () => { const a = [...Array(12)].map((_, k) => k + 1);
            for (let k = 11; k > 0; k--) { const j = Math.floor(R() * (k + 1)); [a[k], a[j]] = [a[j], a[k]]; } return a; };
        const e = Engine.fromState(sd, { racks: { white_unentered: order(), white_saved: [], black_unentered: order(), black_saved: [] },
            occupancy: {}, dice: [[1, false], [1, false]], current_player: R() < 0.5 ? 'white' : 'black',
            stages: { white: 'opening', black: 'opening' }, first_move: null });
        const target = 6 + Math.floor(R() * 50);              // turns 6..55
        let over = false;
        for (let t = 0; t < target; t++) {
            roll(e, R);
            const pair = await choose(net, e);
            apply(e, pair);
            if (e.checkGameOver()[0]) { over = true; break; }
            e.updateNoSaveCounter(); e.switchTurn(); stageNow(e);
        }
        if (over) { fs.appendFileSync(outp, JSON.stringify({ seed, skipped: 'game over' }) + '\n'); continue; }
        roll(e, R);
        const me = e.currentPlayer;
        const ranked = await choose(net, e, { returnScores: true });
        if (!Array.isArray(ranked) || !ranked[0] || !ranked[0].pair) { fs.appendFileSync(outp, JSON.stringify({ seed, skipped: 'no choice' }) + '\n'); continue; }
        // top 3 with distinct resulting positions
        const base = toState(e), cands = [], seen = new Set();
        for (const r of ranked) {
            if (cands.length >= 3 || r.pair.some(A.isDraw)) continue;
            const f = Engine.fromState(sd, base); apply(f, r.pair);
            const key = JSON.stringify(toState(f).occupancy) + JSON.stringify(toState(f).racks);
            if (seen.has(key)) continue;
            seen.add(key); cands.push(r);
        }
        if (cands.length < 2) { fs.appendFileSync(outp, JSON.stringify({ seed, skipped: 'one move' }) + '\n'); continue; }
        const m = cands.map(() => []);
        for (let j = 0; j < PLAYS; j++) {
            for (let c = 0; c < cands.length; c++) {
                const f = Engine.fromState(sd, base); apply(f, cands[c].pair);
                m[c].push(await playOut(net, f, me, rng(seed * 1000 + j + 7)));
            }
        }
        const r = { seed, turn: target, stages: Object.assign({}, e.stages), unsaved: [unsaved(e, me), unsaved(e, me === 'white' ? 'black' : 'white')],
                    v: cands.map(c => +(c.score / A.SCORE_SCALE * 12).toFixed(3)), m, secs: Math.round((Date.now() - t0) / 1000) };
        fs.appendFileSync(outp, JSON.stringify(r) + '\n');
        console.log(seed, 'turn', target, 'secs', r.secs);
    }
})();
