/* Shared by fort_play.js and match_play.js: apply each ranked pair, ask the
 * outcome head, and pick by head_layer.choose. Returns an index or -1 (plain). */
const A = require('../../agent.js');
const H = require('./head_layer.js');

async function headRank(net, e, ranked, player, eqFn, plain) {
    const key = (p) => JSON.stringify(A.dedupeSavePair(p));
    const snaps = [], idx = [];
    const exact = ranked.map(r => r.score === Infinity ? eqFn(99) : r.pair.some(A.isDraw) ? eqFn(0) : null);
    const values = ranked.map(r => r.score === Infinity ? 99 : r.score / A.SCORE_SCALE * 12);
    ranked.forEach((r, i) => {
        if (exact[i] !== null) return;
        const root = e.moves.length;
        for (const m of r.pair) if (!A.isPass(m)) e.applyMove(m, false);
        snaps.push(e.snapshot()); idx.push(i);
        while (e.moves.length > root) e.undoLastMove();
    });
    const out = snaps.length ? await net.outcome(snaps, player) : [];
    const P = ranked.map(() => null);
    idx.forEach((i, j) => { P[i] = out[j]; });
    const pi = ranked.findIndex(r => key(r.pair) === key(plain));
    return H.choose(ranked, values, P, exact, eqFn, pi);
}

module.exports = { headRank };
