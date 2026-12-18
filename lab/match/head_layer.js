/* ROADMAP D step 3 (lab): the outcome head as a match layer, ANCHORED TO THE VALUE.
 * The head's ranking of candidates is noisy (its mean margin correlates only
 * 0.5-0.9 with the value across one position's candidates), so argmax over ~40
 * candidates of its P(win) picks moves the value rates worse (fortress test,
 * first cut: 27.8% wins vs the rule's 51.2%). So: the value keeps the MEAN; the
 * head supplies P(draw) and the SHAPE of the margin distribution, shifted so its
 * mean equals the value's; only candidates within WINDOW points of the best
 * value are considered; the plain pick stands unless another beats it by THRESH.
 *   rank(ranked, P, values, eqFn) -> index into ranked, or -1 (keep plain)
 * P[i] = 26 probabilities (margin -12..12, then draw) or null (exact: win/draw
 * move, values[i] already an equity via eqFn). eqFn(m) = match equity of margin
 * m (0 = drawn game). */
const WINDOW = +(process.env.HEAD_WINDOW || 0.5);
const THRESH = +(process.env.HEAD_THRESH || 0.02);

function shifted(p, v) {
    // the no-draw margin distribution moved so its mean is v (points)
    let t = 0, mu = 0;
    for (let k = 0; k < 25; k++) { t += p[k]; mu += p[k] * (k - 12); }
    if (t <= 0) return null;
    mu /= t;
    const d = v - mu, fl = Math.floor(d), fr = d - fl, q = new Array(25).fill(0);
    for (let k = 0; k < 25; k++) {
        const w = p[k] / t;
        const a = Math.max(0, Math.min(24, k + fl)), b = Math.max(0, Math.min(24, k + fl + 1));
        q[a] += w * (1 - fr); q[b] += w * fr;
    }
    return q;
}

function gauss(c) {
    const q = new Array(25).fill(0);
    let t = 0;
    for (let k = 0; k < 25; k++) if (k !== 12) { q[k] = Math.exp(-0.5 * ((k - 12 - c) / 1.84) ** 2); t += q[k]; }
    return q.map(x => x / t);
}

function equity(p, v, eqFn) {
    // the value's targets scored a draw as 0, so its mean is (1 - P(draw)) x the
    // no-draw mean: the no-draw distribution is centred on v / (1 - P(draw))
    const pd = p[25];
    const c = Math.max(-12, Math.min(12, v / Math.max(1 - pd, 0.05)));
    // HEAD_MODE=drawonly: the head gives only P(draw); the no-draw margin is a
    // Gaussian around c (sd 1.84, self-play residual of the value)
    const q = process.env.HEAD_MODE === 'drawonly' ? gauss(c) : shifted(p, c);
    if (!q) return eqFn(0);
    let e = 0;
    for (let k = 0; k < 25; k++) {
        const m = k - 12;
        e += q[k] * (m === 0 ? 0.5 * (eqFn(1) + eqFn(-1)) : eqFn(m));
    }
    return pd * eqFn(0) + (1 - pd) * e;
}

/* exact[i] = an equity already known (a winning pair, a draw call), else null. */
function choose(ranked, values, P, exact, eqFn, plainIdx) {
    let vbest = -Infinity;
    values.forEach((v, i) => { if (exact[i] === null && v > vbest) vbest = v; });
    const E = ranked.map((r, i) => exact[i] !== null ? exact[i]
        : (P[i] && values[i] >= vbest - WINDOW ? equity(P[i], values[i], eqFn) : null));
    let bi = -1;
    E.forEach((v, i) => { if (v !== null && (bi < 0 || v > E[bi])) bi = i; });
    if (bi < 0) return -1;
    if (plainIdx >= 0 && E[plainIdx] !== null && !(E[bi] > E[plainIdx] + THRESH)) return -1;
    if (plainIdx >= 0 && E[plainIdx] === null && exact[bi] === null) {
        // the plain pick fell outside the window (it can't: it is the value's
        // best up to the agent's own rules) -- keep it
        return -1;
    }
    return bi;
}

module.exports = { choose, equity, shifted, WINDOW, THRESH };
