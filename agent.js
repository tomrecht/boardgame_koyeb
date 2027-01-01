/* 2-ply move selection, ported from agent_gnn.py (step 6.3 of PORTING.md).
 *
 * Mirrors GNNAgent.select_move_pair as the SERVED app configures it:
 * use_prefilter=true, first_move_prefilter=12, prefilter_top_k=40,
 * prefilter_min_k=5, frac and score_alpha unset, enable_never_good=false.
 * `_fix_never_good` is therefore not ported -- it is off by default and is a
 * hand-coded patch over value-head errors that TD is meant to fix instead.
 *
 * Every tie is broken on the canonical move key rather than on enumeration
 * order (see agent_gnn._move_sort_key): sets of move tuples iterate in
 * hash-seed order in Python, which used to make the agent's answer depend on
 * the process. Reproducing THAT would be impossible; reproducing the canonical
 * order is exact.
 *
 * Scoring goes through infer.js, which matched Python to 4.5e-08 -- close, but
 * not bit-exact, so an exact score TIE in Python can be a 1e-8 gap here. That
 * is the one place this port cannot be made identical by construction; see
 * PORTING.md 6.4 for how the trace-diff treats it.
 */
const _AG = (typeof require !== 'undefined') ? require('./engine.js')
                                             : (typeof window !== 'undefined' ? window : self);
const _AH = (typeof require !== 'undefined') ? require('./heuristic.js')
                                             : (typeof window !== 'undefined' ? window : self);

const SCORE_SCALE = 1000.0;

const PASS = { piece: null, lone: 0, dest: 0, roll: 0 };
const DRAW = { piece: null, lone: 1, dest: 1, roll: 1 };
const isPass = (m) => m.piece === null && m.lone === 0;
const isDraw = (m) => m.piece === null && m.lone === 1;
const isSave = (m) => m.piece !== null && m.dest === 'save';
const isBlockSave = (m) => m.piece !== null && m.dest === 0 && m.roll === 0;

/* Where every piece sits: tile index, -2 saved, -1 racked. Two pairs with the
   same key leave the board in the same state. */
function pieceLocs(engine) {
    return engine.pieces.map(p => p.tile >= 0 ? p.tile : (p.rack === 'saved' ? -2 : -1)).join(',');
}

/* The position as the GAME sees it, for "same outcome" tie-breaks (owner,
   2026-12-14): unsaved pieces where they stand, blanks interchangeable, a lone
   last numbered piece in the endgame as the blank it is about to become, the
   rack in order, and only HOW MANY are saved -- which pieces were banked never
   matters again. Banking a blank beside a numbered piece on its goal and banking
   the numbered piece are then one outcome (game 54f97029 t51), and the line that
   banks the number is taken. Twin of _outcome_key in agent_gnn.py. */
function outcomeKey(engine) {
    const parts = [];
    for (const side of ['white', 'black']) {
        const mine = engine.pieces.filter(p => p.player === side);
        const unsaved = mine.filter(p => p.rack !== 'saved');
        const lastBlank = unsaved.length === 1 && engine.getGameStage(side) === 'endgame';
        const lab = (p) => (p.number <= 6 && !lastBlank) ? String(p.number) : 'x';
        const board = unsaved.filter(p => p.tile >= 0).map(p => lab(p) + '@' + p.tile).sort();
        const rack = engine.unenteredRack(side).map(lab);
        parts.push(side[0] + ':' + board.join(',') + '|' + rack.join(',') + '|' + (mine.length - unsaved.length));
    }
    return parts.join(';');
}

/* Everything the heuristic reads: placement plus the dice. */
function positionKey(engine) {
    return pieceLocs(engine) + '|' + (engine.dice[0].used ? 1 : 0) + (engine.dice[1].used ? 1 : 0);
}

/* How many of a pair's moves shuffle a piece around, as opposed to saving it
   or passing -- the legibility cost of a line. */
function pairRelocations(pair) {
    return pair.filter(m => m.piece !== null && m.dest !== 'save' && m.dest !== 0).length;
}

const cmpKey = (a, b) => {
    for (let i = 0; i < a.length; i++) {
        if (a[i] < b[i]) return -1;
        if (a[i] > b[i]) return 1;
    }
    return 0;
};
const pairKey = (pair) => pair.map(_AG.moveKey);
const cmpPairKey = (a, b) => {
    const ka = pairKey(a), kb = pairKey(b);
    for (let i = 0; i < ka.length; i++) {
        const c = cmpKey(ka[i], kb[i]);
        if (c) return c;
    }
    return 0;
};

/* Exact ties only: prefer the pair that banks more NUMBERED pieces (owner,
   2026-12-14). Banking a blank beside a numbered piece on the same goal can tie
   exactly with banking the numbered one -- the last-piece rule blanks whatever is
   left -- but the board then shows a number left behind. Cosmetic; twin of
   _numbered_saves in agent_gnn.py. */
const numberedSaves = (pair) => pair.filter(m => isSave(m) && m.piece && m.piece[1] <= 6).length;

/* A piece can be saved at most once per turn: if both halves resolved to the
   same piece-id, drop the second to a pass. */
function dedupeSavePair(pair) {
    const pid = (m) => (isSave(m) ? m.piece[0] + ',' + m.piece[1] : null);
    const a = pid(pair[0]), b = pid(pair[1]);
    return (a !== null && a === b) ? [pair[0], PASS] : pair;
}

/* agent_gnn._select_filtered, with the served knobs. Ties break canonically. */
function selectFiltered(scored, opts) {
    const n = scored.length;
    if (!n) return [];
    const s = scored.slice().sort((x, y) => (y.score - x.score) || cmpPairKey(x.pair, y.pair));

    let cutCount = n;
    const alpha = opts.prefilterScoreAlpha;
    if (alpha !== null && alpha !== undefined && alpha < 1.0) {
        const best = s[0].score, worst = s[n - 1].score, spread = best - worst;
        cutCount = spread <= 1e-12 ? n : s.filter(x => x.score >= best - alpha * spread).length;
    }
    let ceil = opts.prefilterTopK || n;
    if (opts.prefilterFrac !== null && opts.prefilterFrac !== undefined) {
        ceil = Math.min(ceil, Math.max(1, Math.round(opts.prefilterFrac * n)));
    }
    const minK = opts.prefilterMinK || 1;
    let k = Math.max(cutCount, Math.min(minK, n));
    k = Math.min(k, ceil);
    k = Math.max(1, Math.min(k, n));
    return s.slice(0, k).map(x => x.pair);
}

/* Difficulty-controlled index. 1 (or unset) = argmax; below that, top-p over a
   z-scored softmax, so the agent plays weaker without picking absurd moves. */
function pickMoveIndex(scores, difficulty, rand) {
    const n = scores.length;
    const d = (difficulty === null || difficulty === undefined) ? 1.0 : difficulty;
    if (n <= 1 || d >= 0.999) {
        let best = 0;
        for (let i = 1; i < n; i++) if (scores[i] > scores[best]) best = i;
        return best;
    }
    const dd = Math.max(0, Math.min(1, d));
    const mean = scores.reduce((a, b) => a + b, 0) / n;
    let std = Math.sqrt(scores.reduce((a, b) => a + (b - mean) * (b - mean), 0) / n);
    if (!(std > 1e-6)) std = 1.0;
    const temp = 0.4 + (1 - dd) * 2.6;
    const topP = 0.25 + (1 - dd) * 0.75;
    const max = Math.max(...scores);
    const z = scores.map(v => (v - max) / (std * temp));
    const zmax = Math.max(...z);
    const e = z.map(v => Math.exp(v - zmax));
    const sum = e.reduce((a, b) => a + b, 0);
    const probs = e.map(v => v / sum);
    const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    let cum = 0, k = 0;
    for (const [p] of order) { if (cum < topP) k++; cum += p; }
    k = Math.max(1, Math.min(k, n));
    const keep = order.slice(0, k);
    const tot = keep.reduce((a, x) => a + x[0], 0);
    let r = (rand || Math.random)() * tot;
    for (const [p, i] of keep) { r -= p; if (r <= 0) return i; }
    return keep[keep.length - 1][1];
}

/* OPPONENT CERTAIN TO WIN NEXT TURN: BANK AS MANY AS YOU CAN (owner, 2026-10-01).
   Their last one or two pieces are blanks on goal 1, so ANY roll banks them (an
   exact 1 or, from the highest goal they hold, anything higher), and nothing we do can
   stop it: goals cannot be blocked and pieces on them cannot be captured. If we
   cannot win this turn -- and the search returns a winning pair before it ever
   gets to scoring -- the game is lost and only the margin is still in play, so
   the pair that banks the most of our own pieces is right whatever the net says.
   The net was seen to prefer bringing a piece onto a goal for a turn that never
   comes. The lone-blank case was added 2026-10-03 after the net did it again
   against one blank. Deliberately narrow otherwise; the twin is in agent_gnn.py. */
function opponentWinsNextTurnRegardless(engine, player) {
    const opp = player === 'white' ? 'black' : 'white';
    if (engine.unenteredRack(opp).length) return false;
    const left = engine.pieces.filter(p => p.player === opp && p.tile >= 0);
    if (left.length < 1 || left.length > 2) return false;
    return left.every(p => p.number > 6 && engine.graph.types[p.tile] === 'save'
                                        && engine.graph.numbers[p.tile] === 1);
}
function ownSaves(pair, player) {
    return pair.filter(m => isSave(m) && m.piece[0] === player).length;
}
/* ...AND NO SHUFFLING (owner, 2026-10-07). With the game lost, moving pieces
   about the field means nothing, so among the max-save pairs keep those where
   every half is a pass, an own save, or a tile move onto a goal the piece can
   bank from (its own goal if numbered, from anywhere; any goal if blank, but not
   from another goal -- owner: shuffling between goals) -- pointless too unless
   it enables a save, but it looks human. An entry onto home counts as quiet: it
   is the rack obligation, not a choice. If no pair qualifies (some forced move),
   the max-save set stands. Twin of _quiet_pair in agent_gnn.py. */
function quietPair(engine, pair, player) {
    // Call with the engine at the TURN START: a half's origin is the piece's
    // tile there, or the first half's destination if the same piece moved first.
    const tileOf = (d) => engine.graph.indexOf(d[0], d[1]);
    return pair.every((m, i) => {
        if (isPass(m)) return true;
        if (!m.piece || m.piece[0] !== player) return false;
        if (isSave(m)) return true;
        if (!Array.isArray(m.dest) || !(m.roll > 0)) return false;   // dest is [ring, pos]
        const t = tileOf(m.dest);
        if (t === engine.home) return true;
        if (engine.graph.types[t] !== 'save') return false;
        if (m.piece[1] <= 6) return engine.graph.numbers[t] === m.piece[1];
        // A blank: any goal, but not from another goal -- that is shuffling.
        const prev = i === 1 ? pair[0] : null;
        const from = (prev && prev.piece && prev.piece[0] === m.piece[0] && prev.piece[1] === m.piece[1]
                      && Array.isArray(prev.dest))
            ? tileOf(prev.dest)
            : (engine.pieces.find(p => p.player === m.piece[0] && p.number === m.piece[1]) || {}).tile;
        return !(from >= 0 && engine.graph.types[from] === 'save');
    });
}

/* NEVER LEAVE A DIE UNUSED WHEN A SAVE IS AVAILABLE FOR IT (owner, 2026-10-02).
   Measured: in 3 of 1,002 midgame positions with a blank save legal, the net
   played one move and passed a die that could still have saved a piece -- a save
   given away for nothing (goals cannot be blocked, pieces on them cannot be
   captured). So a candidate pair that ends with a die unused while a save (blank
   OR numbered) is legal for it is dropped, whenever any candidate survives.
   IF A STRONGER MODEL IS EVER TRAINED, TRY IT WITH THIS RULE OFF: it may have
   learned this itself, and conceivably a piece left unsaved is sometimes worth
   keeping on the board as a spare capturer. Twin in agent_gnn.py.
   Call with the engine IN the pair's resulting position. getValidMoves rewrites
   the mover's stage, which other candidates read, so it is put back. */
function wastesSave(engine, pair, player) {
    const played = pair.filter(m => !isPass(m) && !isDraw(m));
    if (played.length >= 2) return false;
    if (played.some(m => m.dest === 0 && m.roll === 0)) return false;   // block-save: both dice
    if (engine.dice.every(d => d.used)) return false;
    const stage = engine.stages[player];
    const any = engine.getValidMoves().some(m => isSave(m) && m.piece[0] === player);
    engine.stages[player] = stage;
    return any;
}

/* KEEP A LAST NUMBERED PIECE ON ITS GOAL (owner, 2026-10-12). Drop a pair that
   leaves the mover one unsaved piece, numbered, which began the turn on its own
   goal and is now off it, unless the pair captured. Twin of _strands_last_piece
   in agent_gnn.py, which says why. Call with the engine IN the pair's resulting
   position, the pair's moves being the last entries of engine.moves. */
function strandsLastPiece(engine, pair, player) {
    const k = pair.filter(m => !isPass(m) && !isDraw(m)).length;
    if (!k) return false;
    const left = engine.pieces.filter(p => p.player === player && p.rack !== 'saved');
    if (left.length !== 1 || left[0].number > 6) return false;
    const piece = left[0];
    const g = engine.graph;
    const onOwnGoal = (t) => t >= 0 && g.types[t] === 'save' && g.numbers[t] === piece.number;
    if (onOwnGoal(piece.tile)) return false;
    const done = engine.moves.slice(-k);
    if (done.some(mv => mv.capturedPiece)) return false;
    const own = done.find(mv => mv.piece === piece);
    return !!own && onOwnGoal(own.originTile);
}

/* NOTHING LEFT TO ATTACK: KEEP NUMBERED PIECES ON THEIR GOALS (owner, 2026-12-14).
   When every unsaved opponent piece sits on a goal it banks from (a blank on any
   goal, a numbered piece on its own) and none is in the rack or on home, there is
   nothing to capture or wall -- pieces on goals cannot be captured, goals cannot
   be blocked -- so stepping a numbered piece off its own goal only costs: it
   drops the mover out of the endgame (no higher-die banking) and the piece needs
   its goal and an exact die again. Owner's sum7 game 360706b0 t62: black x@G1
   1@G1 6@G6 vs white's last blank on G3, roll 4-5, stepped the 1 off to 3.2
   (lookahead: pO 32/36 the same for every pair, the net decided the rest) and lost
   12-10 instead of 12-11. Such a pair is dropped whenever any candidate survives.
   Twin of _leaves_goal_idly in agent_gnn.py. Call as strandsLastPiece. */
function leavesGoalIdly(engine, pair, player) {
    const k = pair.filter(m => !isPass(m) && !isDraw(m)).length;
    if (!k) return false;
    const opp = player === 'white' ? 'black' : 'white';
    if (engine.unenteredRack(opp).length) return false;
    const g = engine.graph;
    const banksFrom = (p, t) => t >= 0 && g.types[t] === 'save' && (p.number > 6 || g.numbers[t] === p.number);
    if (!engine.pieces.every(p => p.player !== opp || p.tile < 0 || banksFrom(p, p.tile))) return false;
    return engine.moves.slice(-k).some(mv => {
        const p = mv.piece;
        return p.player === player && p.number <= 6 && p.rack !== 'saved'
            && g.types[mv.originTile] === 'save' && g.numbers[mv.originTile] === p.number
            && !(p.tile >= 0 && g.types[p.tile] === 'save' && g.numbers[p.tile] === p.number);
    });
}

/* ENDGAME LOOKAHEAD (owner, 2026-10-08). The opponent has at most two unsaved
   pieces, so their next turn may end the game -- and on a roll that does, the
   result is EXACT: they win by our unsaved count, however they do it. The net
   valued a piece stepped onto a goal as nearly a saved piece even then. Twin of
   _opponent_near_finish / _select_with_lookahead in agent_gnn.py. */
const LOOKAHEAD_PIECES = 12;
function opponentNearFinish(engine, player) {
    const opp = player === 'white' ? 'black' : 'white';
    return LOOKAHEAD_PIECES - engine.savedRack(opp).length <= 2;
}

const ROLLS_21 = [];
for (let a = 1; a <= 6; a++) for (let b = a; b <= 6; b++) ROLLS_21.push([a, b, (a === b ? 1 : 2) / 36]);

/* Can `opp`, to move, bank everything on the dice as set? Board left as found. */
function canFinish(engine, opp, base) {
    for (const m of engine.getValidMoves()) {
        if (isPass(m) || isDraw(m)) continue;
        engine.applyMove(m, false);
        let won = engine.checkGameOver()[0] === opp;
        if (!won && !engine.dice.every(d => d.used)) {
            const mid = engine.moves.length;
            for (const m2 of engine.getValidMoves()) {
                if (isPass(m2) || isDraw(m2)) continue;
                engine.applyMove(m2, false);
                won = engine.checkGameOver()[0] === opp;
                while (engine.moves.length > mid) engine.undoLastMove();
                if (won) break;
            }
        }
        while (engine.moves.length > base) engine.undoLastMove();
        if (won) return true;
    }
    return false;
}

/* P(`opp`, moving next from here -- our pair applied, turn not yet switched --
   can bank out on the roll they get). Enters their turn the way switchTurn
   does, without rolling, and undoes it exactly, including the last-piece
   rule's renumbering (agent_gnn._enter_opponent_turn_deterministic). */
function oppFinishProb(engine, opp) {
    const saved = {
        player: engine.currentPlayer,
        dice: engine.dice.map(d => [d.value, d.used]),
        firstMove: engine.firstMove,
        stages: Object.assign({}, engine.stages),
    };
    engine.firstMove = null;
    engine.currentPlayer = opp;
    const before = new Map(engine.pieces.filter(p => p.number <= 6).map(p => [p, p.number]));
    engine.applyLastPieceRule();
    const renumbered = [...before].filter(([p, n]) => p.number !== n);
    const base = engine.moves.length;
    let prob = 0;
    try {
        for (const [d1, d2, w] of ROLLS_21) {
            engine.dice[0].value = d1; engine.dice[0].used = false;
            engine.dice[1].value = d2; engine.dice[1].used = false;
            if (canFinish(engine, opp, base)) prob += w;
        }
    } finally {
        while (engine.moves.length > base) engine.undoLastMove();
        for (const [p, n] of renumbered) {
            if (engine.lookup.get(p.player + ',' + p.number) === p) engine.lookup.delete(p.player + ',' + p.number);
            p.number = n;
            engine.lookup.set(p.player + ',' + n, p);
        }
        engine.currentPlayer = saved.player;
        engine.dice.forEach((d, i) => { d.value = saved.dice[i][0]; d.used = saved.dice[i][1]; });
        engine.firstMove = saved.firstMove;
        Object.assign(engine.stages, saved.stages);
    }
    return prob;
}

/* Enter the next player's turn the way switchTurn does, without rolling, and
   undo it exactly (oppFinishProb's own steps, reusable). */
function enterNextTurn(engine) {
    const saved = { player: engine.currentPlayer, dice: engine.dice.map(d => [d.value, d.used]),
                    firstMove: engine.firstMove, stages: Object.assign({}, engine.stages),
                    base: engine.moves.length };
    engine.firstMove = null;
    engine.currentPlayer = engine.currentPlayer === 'white' ? 'black' : 'white';
    const before = new Map(engine.pieces.filter(p => p.number <= 6).map(p => [p, p.number]));
    engine.applyLastPieceRule();
    saved.renumbered = [...before].filter(([p, n]) => p.number !== n);
    return saved;
}
function leaveTurn(engine, saved) {
    while (engine.moves.length > saved.base) engine.undoLastMove();
    for (const [p, n] of saved.renumbered) {
        if (engine.lookup.get(p.player + ',' + p.number) === p) engine.lookup.delete(p.player + ',' + p.number);
        p.number = n;
        engine.lookup.set(p.player + ',' + n, p);
    }
    engine.currentPlayer = saved.player;
    engine.dice.forEach((d, i) => { d.value = saved.dice[i][0]; d.used = saved.dice[i][1]; });
    engine.firstMove = saved.firstMove;
    Object.assign(engine.stages, saved.stages);
}

/* Match awareness: how many rounds before the opponent could call a draw the
   agent starts working towards a save, and how far below the best chance of
   banking next turn a pair may be and still be kept. */
const DRAW_WINDOW = 3;
const DRAW_P_SLACK = 0.05;
// drawValue (points) at or beyond which the hard last-game rules apply, and how
// far below the best pair's value a draw must be (points) before the soft rule
// also works towards a save in the last DRAW_WINDOW rounds.
const DRAW_SURE = 11;
const DRAW_PRESS_PTS = 2;

const sealedIn = (engine, player) => engine.pieces.some(p => p.player === player && engine.pieceSealed(p));

/* From the position after our pair: the chance (over the 21 rolls) that on
   our NEXT turn we can bank a piece, i.e. reset the no-save count. The
   opponent's move in between is ignored (it cannot touch pieces on goals).
   A block-save counts only for a side that is itself sealed in: for the side
   holding the seal it is always on offer, so it made holding the wall look like
   certain progress (owner's game 8b0b5a36, 2027-01-01: passed into the draw that
   lost it the match). Board left as found. */
function pSaveNextTurn(engine, player) {
    let p = 0;
    const blockCounts = sealedIn(engine, player);
    const s1 = enterNextTurn(engine);
    try {
        const s2 = enterNextTurn(engine);
        try {
            for (const [d1, d2, w] of ROLLS_21) {
                engine.dice[0].value = d1; engine.dice[0].used = false;
                engine.dice[1].value = d2; engine.dice[1].used = false;
                if (bestBanks(engine, player) > 0 || (blockCounts && engine.getValidMoves().some(isBlockSave))) p += w;
            }
        } finally { leaveTurn(engine, s2); }
    } finally { leaveTurn(engine, s1); }
    return p;
}

/* Most of its own pieces `side`, to move with the dice as set, can bank this
   turn (0-2). Board left as found. */
function bestBanks(engine, side) {
    const base = engine.moves.length;
    const saved0 = engine.savedRack(side).length;
    // Exact pruning: a bank needs the piece ON a goal, so only a bank or a step
    // onto a goal can lead to one this turn, and only a bank can follow.
    const onGoal = (m) => Array.isArray(m.dest)
        && engine.graph.types[engine.graph.indexOf(m.dest[0], m.dest[1])] === 'save';
    // ...unless a first move is forced (a rack entry or a captured piece's
    // return: no pass offered), after which a bank may still follow.
    const moves1 = engine.getValidMoves();
    const forced = !moves1.some(isPass);
    let best = 0;
    for (const m of moves1) {
        if (isPass(m) || isDraw(m) || !(forced || m.dest === 'save' || onGoal(m))) continue;
        engine.applyMove(m, false);
        best = Math.max(best, engine.savedRack(side).length - saved0);
        if (!engine.dice.every(d => d.used) && engine.checkGameOver()[0] !== side) {
            const mid = engine.moves.length;
            for (const m2 of engine.getValidMoves()) {
                if (m2.dest !== 'save' || m2.piece === null) continue;
                engine.applyMove(m2, false);
                best = Math.max(best, engine.savedRack(side).length - saved0);
                while (engine.moves.length > mid) engine.undoLastMove();
                if (best >= 2) break;
            }
        }
        while (engine.moves.length > base) engine.undoLastMove();
        if (best >= 2) break;
    }
    return best;
}

/* TWO-SIDED LOOKAHEAD (owner, 2026-11-09; game f4252fca t50: black stepped
   its 3 off G3 with 2-2, from 11/36 to 0/36 to finish next turn, and the
   opponent-only lookahead gave both moves the same P(finish)). From the position
   after our pair: the opponent's chance to bank out (pO, exact), the pieces they
   keep when they miss (banking as many as they can), and OUR chance to bank out
   on the turn after a miss (pM; their move in between is ignored -- it cannot
   touch pieces on goals). Move generation only. */
/* Exact: a bank takes one die and needs the piece ON a goal, and a turn has
   two dice -- so 3+ unsaved pieces can never finish in one turn, and 2 only if
   both already stand on goals. */
function cannotFinish(engine, side) {
    const left = engine.pieces.filter(p => p.player === side && p.rack !== 'saved');
    if (left.length > 2) return true;
    return left.length === 2 && !left.every(p => p.tile >= 0 && engine.graph.types[p.tile] === 'save');
}
function lookaheadStats(engine, player, needSelf, needLeft = false) {
    const opp = player === 'white' ? 'black' : 'white';
    const oppLeft = LOOKAHEAD_PIECES - engine.savedRack(opp).length;
    let pO = 0, left = 0, wMiss = 0, pM = 0;
    const s1 = enterNextTurn(engine);
    try {
        // Ours first: when we cannot finish next turn, the self term is zero and
        // the opponent's leftover count is never used.
        if (needSelf && !cannotFinish(engine, player)) {
            const s2 = enterNextTurn(engine);
            try {
                for (const [d1, d2, w] of ROLLS_21) {
                    engine.dice[0].value = d1; engine.dice[0].used = false;
                    engine.dice[1].value = d2; engine.dice[1].used = false;
                    if (canFinish(engine, player, engine.moves.length)) pM += w;
                }
            } finally { leaveTurn(engine, s2); }
        }
        const oppCan = oppLeft <= 2 && !cannotFinish(engine, opp);
        for (const [d1, d2, w] of ROLLS_21) {
            engine.dice[0].value = d1; engine.dice[0].used = false;
            engine.dice[1].value = d2; engine.dice[1].used = false;
            if (oppCan && canFinish(engine, opp, engine.moves.length)) { pO += w; continue; }
            if (pM > 0 || needLeft) { left += w * (oppLeft - bestBanks(engine, opp)); wMiss += w; }
        }
    } finally { leaveTurn(engine, s1); }
    return { pO, pM, left: wMiss > 0 ? left / wMiss : oppLeft };
}
function selfNearFinish(engine, player) {
    return LOOKAHEAD_PIECES - engine.savedRack(player).length <= 2;
}

/* Every candidate the shallow search keeps (same prefilter, same rules),
   rescored as P(finish) * exact final margin + (1 - P(finish)) * net value.
   Move generation only; no extra net evaluations. */
async function selectWithLookahead(engine, W, moves, player, o) {
    const stages0 = Object.assign({}, engine.stages);
    let ranked;
    try {
        ranked = await selectMovePair(engine, W, moves, player,
                                      Object.assign({}, o, { returnScores: true, _inLookahead: true }));
    } finally {
        Object.assign(engine.stages, stages0);
    }
    if (!ranked.length || ranked[0].pair === undefined) return ranked;     // a bare pair: nothing to score
    if (ranked[0].score === Infinity) return o.returnScores ? ranked : ranked[0].pair;
    const drawPair = [DRAW, PASS];
    const drawLegal = ranked.some(r => isDraw(r.pair[0]));
    // A draw's value: 0, or in a match what selectMovePair scored it at.
    const drawScore = drawLegal ? ranked.find(r => isDraw(r.pair[0])).score : 0.0;
    const scored = ranked.filter(r => !isDraw(r.pair[0]));
    if (!scored.length) return o.returnScores ? ranked : (drawLegal ? drawPair : [PASS, PASS]);

    const opp = player === 'white' ? 'black' : 'white';
    const oppNear = opponentNearFinish(engine, player);
    const selfLook = o.lookaheadSelf !== false;
    const root = engine.moves.length;
    const vals = [], cands = [], outcomes = [], shallow = [], pMs = [], memo = new Map();
    try {
        for (const r of scored) {
            for (const m of r.pair) if (!isPass(m)) engine.applyMove(m, false);
            const key = pieceLocs(engine);
            const okey = outcomeKey(engine);
            if (!memo.has(key)) {
                const vLose = -(LOOKAHEAD_PIECES - engine.savedRack(player).length) / LOOKAHEAD_PIECES * SCORE_SCALE;
                if (selfLook && selfNearFinish(engine, player)) {
                    // The opponent's leftover count also CAPS the net below; it
                    // can only bind when the net claims more than oppLeft - 2.
                    const oppLeft = LOOKAHEAD_PIECES - engine.savedRack(opp).length;
                    const needLeft = r.score > (oppLeft - 2) / LOOKAHEAD_PIECES * SCORE_SCALE;
                    const st = lookaheadStats(engine, player, true, needLeft);
                    memo.set(key, [st.pO, vLose, st.pM, st.left / LOOKAHEAD_PIECES * SCORE_SCALE, true]);
                } else {
                    memo.set(key, [oppNear ? oppFinishProb(engine, opp) : 0, vLose, 0, 0, false]);
                }
            }
            while (engine.moves.length > root) engine.undoLastMove();
            const [p, vFin, pM, vWin, two] = memo.get(key);
            // Two-sided: if we miss next turn the game goes on, and its final
            // margin lies between losing by our unsaved pieces and winning by
            // the opponent's leftover ones -- so the net is held to that range
            // (game f4252fca-style lone-blank races: the net valued a 1-in-9
            // miss above the most a win could score).
            const rest = two ? Math.min(vWin, Math.max(vFin, r.score)) : r.score;
            vals.push(p * vFin + (1 - p) * (pM * vWin + (1 - pM) * rest));
            pMs.push(pM);
            shallow.push(r.score);
            cands.push(r.pair);
            outcomes.push(okey);
        }
    } finally {
        Object.assign(engine.stages, stages0);
    }

    if (o.returnScores) {
        const out = vals.map((v, i) => ({ score: v, pair: cands[i] }));
        if (drawLegal) out.push({ score: drawScore, pair: drawPair });
        out.sort((a, b) => (b.score - a.score) || cmpPairKey(a.pair, b.pair));
        return out;
    }
    if (cands.length === 1 && !drawLegal) return dedupeSavePair(cands[0]);
    if (drawLegal && drawScore >= Math.max(...vals)) return drawPair;
    let best = pickMoveIndex(vals, o.difficulty, o.rand);
    const top = vals[best];
    const tied = [];
    for (let i = 0; i < vals.length; i++) if (vals[i] === top) tied.push(i);
    if (tied.length > 1) {
        // Certain to be over (P(finish) = 1) ties every pair with the same saves;
        // the net's own score then decides, as without the lookahead.
        // Equal value: the likelier finish next turn first (two-sided), then the net.
        tied.sort((a, b) => (pMs[b] - pMs[a]) || (shallow[b] - shallow[a])
                            || (numberedSaves(cands[b]) - numberedSaves(cands[a])) || cmpPairKey(cands[a], cands[b]));
        best = tied[0];
    }
    const same = [];
    for (let i = 0; i < outcomes.length; i++) if (outcomes[i] === outcomes[best]) same.push(i);
    if (same.length > 1) {
        same.sort((a, b) => (pairRelocations(cands[a]) - pairRelocations(cands[b]))
                            || (numberedSaves(cands[b]) - numberedSaves(cands[a]))
                            || cmpPairKey(cands[a], cands[b]));
        best = same[0];
    }
    return dedupeSavePair(cands[best]);
}

/* --- close-call deeper search (owner + Claude, 2026-10-21) --------------
   Twin of close_call.py. Where the shallow search is unsure -- the best two
   DISTINCT end positions within T score units -- the top K candidates within T
   are rescored one opponent turn deeper: enter the opponent's turn, and for each
   roll let it pick its reply with this same shallow search; a candidate is worth
   minus the opponent's expected best score (a winning reply is exact). An
   afterstate net scores the opponent's end-of-turn position in the frame it was
   trained in. Full strength only; off unless opts.closeCall.
   PHONE BUDGET: rolls are searched ROLL-MAJOR in CC_ROLL_ORDER -- every
   candidate on one roll, then the next -- and only COMPLETE rounds count, so the
   candidates are always compared on the same rolls; a round is started only if
   the time spent so far plus one more round's average fits closeCallBudgetMs.
   closeCallMaxReplies caps the count instead (close_call.py's MAX_REPLIES, the
   device-independent twin used for the parity check). */
const CC_ROLL_ORDER = [[3, 4], [1, 6], [2, 5], [5, 6], [1, 2], [3, 3], [2, 6], [1, 4], [4, 5],
                       [6, 6], [1, 3], [2, 4], [3, 6], [1, 1], [4, 6], [2, 3], [5, 5], [1, 5],
                       [3, 5], [2, 2], [4, 4]];
/* Hand the browser a turn between searches. The search runs on the page's main
   thread and an await on ORT resolves as a microtask, so without a macrotask
   yield the whole close-call search is one long task (3.8 s measured on desktop,
   2026-10-23) and Chrome offers to kill the page. */
// A macrotask via MessageChannel: unlike setTimeout it is not throttled in a
// background tab (1 s+ per call there), so a hidden game still moves.
const ccYield = () => new Promise(r => {
    if (typeof MessageChannel === 'undefined') { setTimeout(r, 0); return; }
    const ch = new MessageChannel(); ch.port1.onmessage = () => { ch.port1.close(); r(); }; ch.port2.postMessage(0);
});
const ccNow = () => (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now();

/* close_call._outcome: the end position with same-colour blanks
   interchangeable, so two orders of the same moves -- or the same move with
   either of two blanks -- are one candidate, not a close call. */
function ccOutcome(engine, pair) {
    const root = engine.moves.length;
    for (const m of pair) if (!isPass(m)) engine.applyMove(m, false);
    const key = engine.pieces.map(p => p.player + ',' + (p.number <= 6 ? p.number : 0) + ','
                                       + (p.tile >= 0 ? p.tile : (p.rack === 'saved' ? -2 : -1)))
                             .sort().join('|');
    while (engine.moves.length > root) engine.undoLastMove();
    return key;
}

/* agent_gnn._enter_opponent_turn_deterministic: switchTurn's side effects,
   reversibly and without rolling -- the no-save counter, firstMove, the
   player flip and the last-piece rule (tracked, since it has no undo). */
function ccEnterOpponentTurn(engine) {
    const saved = {
        player: engine.currentPlayer,
        dice: engine.dice.map(d => [d.value, d.used]),
        firstMove: engine.firstMove,
        noSave: [engine.noSaveTurns, engine.halfTurns, engine.lastTotalSaved, engine.drawCallable],
        stages: Object.assign({}, engine.stages),
        movesLen: engine.moves.length,
    };
    engine.updateNoSaveCounter();
    engine.firstMove = null;
    engine.currentPlayer = engine.other(engine.currentPlayer);
    const before = new Map(engine.pieces.filter(p => p.number <= 6).map(p => [p, p.number]));
    engine.applyLastPieceRule();
    saved.renumbered = [...before].filter(([p, n]) => p.number !== n);
    return saved;
}

function ccRestoreTurnState(engine, saved) {
    while (engine.moves.length > saved.movesLen) engine.undoLastMove();
    for (const [p, n] of saved.renumbered) {
        if (engine.lookup.get(p.player + ',' + p.number) === p) engine.lookup.delete(p.player + ',' + p.number);
        p.number = n;
        engine.lookup.set(p.player + ',' + n, p);
    }
    engine.currentPlayer = saved.player;
    engine.dice.forEach((d, i) => { d.value = saved.dice[i][0]; d.used = saved.dice[i][1]; });
    engine.firstMove = saved.firstMove;
    [engine.noSaveTurns, engine.halfTurns, engine.lastTotalSaved, engine.drawCallable] = saved.noSave;
    Object.assign(engine.stages, saved.stages);
}

/* One opponent roll, its turn already entered: the mover-frame value, minus
   the opponent's best reply score (close_call._reply_value). */
async function ccReplyValue(engine, W, opp, d1, d2, winValue, o) {
    engine.dice[0].value = d1; engine.dice[0].used = false;
    engine.dice[1].value = d2; engine.dice[1].used = false;
    const moves = engine.getValidMoves();
    const r = await selectMovePair(engine, W, moves, opp, Object.assign({}, o, {
        returnScores: true, closeCall: false, lookahead: false, difficulty: null,
        _rankOut: null, score: o.scoreFor(opp), drawStake: -(o.drawStake || 0),
        drawValue: (o.drawValue === null || o.drawValue === undefined) ? null : -o.drawValue,
    }));
    if (!Array.isArray(r) || !r.length || r[0].pair === undefined) return 0.0;
    const best = Math.max(...r.map(x => x.score));
    return best === Infinity ? winValue : -best;
}

async function selectWithCloseCall(engine, W, moves, player, o) {
    const ranked = [];
    const tPlain = ccNow();
    const plain = await selectMovePair(engine, W, moves, player,
                                       Object.assign({}, o, { closeCall: false, _rankOut: ranked }));
    const st = o.closeCallStats;
    if (st) st.moves = (st.moves || 0) + 1;
    if (ranked.length < 2 || ranked.some(r => r.score === Infinity)) return plain;
    const stages0 = Object.assign({}, engine.stages);
    const cands = [], seen = new Set();
    for (const r of ranked) {
        if (isDraw(r.pair[0]) || !isFinite(r.score)) continue;
        const k = ccOutcome(engine, r.pair);
        if (!seen.has(k)) { seen.add(k); cands.push(r); }
    }
    Object.assign(engine.stages, stages0);
    if (cands.length < 2) return plain;
    const T = o.closeCallT;
    if (cands[0].score - cands[1].score >= T) return plain;
    const top = cands.slice(0, o.closeCallK).filter(r => cands[0].score - r.score < T).map(r => r.pair);
    // SLOW-DEVICE GUARD (2026-10-23): one round of rolls is top.length opponent
    // searches, each about as costly as the plain search just run. If that
    // predicts more than closeCallGuardMs on THIS device, play the plain move:
    // a slow phone must never sit for many seconds. Desktop never trips it.
    const plainMs = ccNow() - tPlain;
    if (plainMs * top.length > o.closeCallGuardMs) {
        if (st) st.skippedSlow = (st.skippedSlow || 0) + 1;
        return plain;
    }

    const opp = engine.other(player);
    const maxRounds = Math.min(21, Math.floor(o.closeCallMaxReplies / top.length));
    const totals = top.map(() => 0);
    let mass = 0, rounds = 0, capped = false;
    const t0 = ccNow();
    try {
        for (const [d1, d2] of CC_ROLL_ORDER) {
            if (rounds >= maxRounds || capped) break;
            const spent = ccNow() - t0;
            if (rounds > 0 && spent + spent / rounds > o.closeCallBudgetMs) break;
            const pr = (d1 === d2 ? 1 : 2) / 36;
            // HARD TIME CAP (owner, 2026-10-23: 2 s): checked before every reply
            // search; a round cut short is discarded whole (candidates must be
            // compared on the same rolls), so with the 1-round cap an overrun
            // plays the plain move.
            const roundVals = [];
            for (let i = 0; i < top.length; i++) {
                // start a reply search only if it should FINISH inside the cap:
                // its cost is estimated as the mean reply so far, or, before
                // the first, the plain search just run (about the same size)
                const el = ccNow() - t0, done = rounds * top.length + i;
                if (el + (done ? el / done : plainMs) > o.closeCallCapMs) { capped = true; break; }
                await ccYield();
                const root = engine.moves.length;
                for (const m of top[i]) if (!isPass(m)) engine.applyMove(m, false);
                const winValue = -(LOOKAHEAD_PIECES - engine.savedRack(player).length) / LOOKAHEAD_PIECES * SCORE_SCALE;
                const snap = ccEnterOpponentTurn(engine);
                try {
                    roundVals.push(pr * await ccReplyValue(engine, W, opp, d1, d2, winValue, o));
                } finally {
                    ccRestoreTurnState(engine, snap);
                    while (engine.moves.length > root) engine.undoLastMove();
                }
            }
            if (capped) break;
            roundVals.forEach((v, i) => { totals[i] += v; });
            mass += pr;
            rounds += 1;
        }
    } finally {
        Object.assign(engine.stages, stages0);
    }
    if (st) {
        st.triggered = (st.triggered || 0) + 1;
        st.rounds = (st.rounds || 0) + rounds;
        st.ms = (st.ms || 0) + (ccNow() - t0);
        st.maxMs = Math.max(st.maxMs || 0, ccNow() - t0);
        if (capped) st.capped = (st.capped || 0) + 1;
    }
    if (!rounds) return plain;
    let best = 0;
    for (let i = 1; i < totals.length; i++) if (totals[i] > totals[best]) best = i;
    const pick = dedupeSavePair(top[best]);
    if (st && cmpPairKey(pick, plain) !== 0) st.changed = (st.changed || 0) + 1;
    if (st) st.lastDeep = totals.map(t => t / mass);
    return pick;
}

/* --- the search ------------------------------------------------------- */

/* Returns the chosen [move1, move2], or the full ranking when returnScores.
 * `score` is async (onnxruntime), so this is too.
 *
 *   score(engineList) -> Promise<number[]>   raw model outputs, one per position
 */
async function selectMovePair(engine, W, moves, player, opts = {}) {
    const o = Object.assign({
        prefilter: true, firstMovePrefilter: 12, prefilterTopK: 40, prefilterMinK: 5,
        prefilterFrac: null, prefilterScoreAlpha: null,
        difficulty: null, returnScores: false, rand: null,
        lookahead: true, lookaheadSelf: true, _inLookahead: false,
        closeCall: false, closeCallT: 3, closeCallK: 3,
        closeCallBudgetMs: 1500, closeCallMaxReplies: Infinity, closeCallStats: null,
        closeCallGuardMs: Infinity, closeCallCapMs: Infinity,
        scoreFor: null, _rankOut: null, drawStake: 0, drawValue: null,
    }, opts);
    const score = o.score;

    // MATCH AWARENESS (owner, 2026-12-18). drawValue = what a drawn game is
    // worth to the mover, in points (-12..12; match.js drawEquivalent, from the
    // match score; null outside a match). The old last-game drawStake +-1 reads
    // as +-12. At +-12 (|v| >= DRAW_SURE) the hard rules: call a draw as soon
    // as it is legal / never call one and never leave the opponent able to.
    // Between them (earlier games, races) the soft ones below: a draw is scored
    // at its value, and a pair after which the opponent could call one is worth
    // no more than it.
    const dv = (o.drawValue === null || o.drawValue === undefined)
        ? (o.drawStake ? 12 * Math.sign(o.drawStake) : null) : o.drawValue;
    if (dv !== null && dv >= DRAW_SURE && moves.some(isDraw))
        return o.returnScores ? [{ score: SCORE_SCALE, pair: [DRAW, PASS] }] : [DRAW, PASS];
    if (dv !== null && dv <= -DRAW_SURE) moves = moves.filter(m => !isDraw(m));
    const avoidDraw = dv !== null && dv <= -DRAW_SURE;
    const softDraw = dv !== null && !avoidDraw && dv < DRAW_SURE;
    const drawScore = dv === null ? 0.0 : dv / 12 * SCORE_SCALE;   // a draw, in score units

    if (o.lookahead && !o._inLookahead && (opponentNearFinish(engine, player)
            || (o.lookaheadSelf && selfNearFinish(engine, player))))
        return selectWithLookahead(engine, W, moves, player, o);

    if (o.closeCall && !o.returnScores && o.scoreFor
            && (o.difficulty === null || o.difficulty === undefined || o.difficulty >= 1))
        return selectWithCloseCall(engine, W, moves, player, o);

    const drawLegal = moves.some(isDraw);
    const lossCertain = opponentWinsNextTurnRegardless(engine, player);
    const drawPair = [DRAW, PASS];

    const moveKeys = [];        // [move1, move2] pairs, GNN-scored
    const snapshots = [];       // the position for each, when not prefiltering
    const outcomeKeys = [];
    const scored = [];          // {score, pair} when prefiltering
    const wastes = [];          // per moveKeys entry: leaves a die unused with a save on
    const strands = [];         // per moveKeys entry: steps a last numbered piece off its goal

    // Move orders transpose heavily -- about half a midgame turn's pairs reach
    // a position some other pair already reached -- and the heuristic is the
    // expensive part, so remember its verdict per position for this turn.
    const evalCache = new Map();
    const heur = () => {
        const key = positionKey(engine);
        let s = evalCache.get(key);
        if (s === undefined) {
            s = _AH.evaluate(engine, W, player).score;
            evalCache.set(key, s);
        }
        return s;
    };
    const record = (pair) => {
        if (o.prefilter) {
            scored.push({ score: heur(), pair });
        } else {
            moveKeys.push(pair);
            snapshots.push(o.snapshot(engine));
            outcomeKeys.push(outcomeKey(engine));
            wastes.push(wastesSave(engine, pair, player));
            strands.push(strandsLastPiece(engine, pair, player) || leavesGoalIdly(engine, pair, player));
        }
    };

    if (moves.some(isPass)) record([PASS, PASS]);

    // A draw is never simulated: apply_move((1,1,1)) sets draw_called without
    // pushing an undo record, so probing it would silently end the game -- and
    // it moves no piece, so the position would encode identically to a pass.
    // Its true value is exactly 0 and is compared directly at the end.
    // Canonical enumeration order, matching Python's: the winning-move
    // short-circuits return the first win they meet, and a position can have
    // several (the same save with either die).
    const candidates = moves.filter(m => !isPass(m) && !isDraw(m)).sort(_AG.moveCmp);

    // --- Stage 1: rank first moves on their own -------------------------
    // Each score here is also that move's (move, pass) pair score -- a pass
    // changes nothing -- so stage 2 gets them back from evalCache for free.
    let movesIter = candidates;
    if (o.prefilter && o.firstMovePrefilter && candidates.length > o.firstMovePrefilter) {
        const firstScored = [];
        for (const move of candidates) {
            const base = engine.moves.length;
            engine.applyMove(move, false);
            if (engine.checkGameOver()[0] === player) {
                while (engine.moves.length > base) engine.undoLastMove();
                const win = [move, PASS];
                return o.returnScores ? [{ score: Infinity, pair: win }] : win;
            }
            // Scored BEFORE the stage is touched, matching the Python twin's
            // order exactly (the block below restores the stage, so the two are
            // equivalent either way -- but the twins are kept textually parallel
            // on purpose).
            const s = heur();
            // Does a save become available after this move? See the twin in
            // agent_gnn.py: stage 1 ranks first moves ALONE, so "step onto the
            // goal with one die, save with the other" is judged on the step and
            // can be culled before the value head sees the save. getSavingDie
            // reads the stages, and stage 1 applies moves without the
            // getValidMoves call that refreshes them, so compute fresh and put
            // it back -- leaving it changed would drift later candidates.
            const prevStage = engine.stages[player];
            engine.stages[player] = engine.getGameStage(player);
            const enables = engine.pieces.some(p => p.player === player
                                                    && engine.getSavingDie(p).length);
            engine.stages[player] = prevStage;
            firstScored.push({ score: s, move, enables });
            while (engine.moves.length > base) engine.undoLastMove();
        }
        firstScored.sort((a, b) => (b.score - a.score) || cmpKey(_AG.moveKey(a.move), _AG.moveKey(b.move)));
        const keep = firstScored.slice(0, o.firstMovePrefilter).map(x => x.move);
        const kept = new Set(keep);
        // A first move that SAVES is never culled, for the same reason save
        // pairs are exempt from the top-K cull below -- nor is one that ENABLES
        // a save as the pair's second half.
        for (const x of firstScored) {
            if (!kept.has(x.move) && (isSave(x.move) || x.enables
                                      || (lossCertain && quietPair(engine, [x.move], player)))) keep.push(x.move);
        }
        movesIter = keep;
    }

    for (const move of movesIter) {
        const base = engine.moves.length;
        engine.applyMove(move, false);

        // A winning move beats any learned value: the net never sees game_over
        // and a won board is maximally out of distribution.
        if (engine.checkGameOver()[0] === player) {
            while (engine.moves.length > base) engine.undoLastMove();
            const win = [move, PASS];
            return o.returnScores ? [{ score: Infinity, pair: win }] : win;
        }

        const stillCaptured = engine.occ[engine.home].some(p => p.player === engine.currentPlayer);
        if (!stillCaptured) record([move, PASS]);

        if (engine.dice.every(d => d.used)) {
            while (engine.moves.length > base) engine.undoLastMove();
            continue;
        }
        const nextMoves = engine.getValidMoves().filter(m => !isPass(m) && !isDraw(m)).sort(_AG.moveCmp);
        if (!nextMoves.length) {
            while (engine.moves.length > base) engine.undoLastMove();
            continue;
        }
        for (const next of nextMoves) {
            engine.applyMove(next, false);
            if (engine.checkGameOver()[0] === player) {
                while (engine.moves.length > base) engine.undoLastMove();
                const win = [move, next];
                return o.returnScores ? [{ score: Infinity, pair: win }] : win;
            }
            record([move, next]);
            engine.undoLastMove();
        }
        while (engine.moves.length > base) engine.undoLastMove();
    }

    // --- Encode only the kept candidates --------------------------------
    if (o.prefilter) {
        if (!scored.length) return drawLegal ? (o.returnScores ? [{ score: drawScore, pair: drawPair }] : drawPair)
                                             : [PASS, PASS];
        // Save pairs are exempt from the heuristic cull: the heuristic can
        // undervalue a save against a flashier non-save, which would drop it
        // before the net ever saw it.
        // With the game lost, a quiet pair (see quietPair) is exempt too, or
        // the filter below would have nothing quiet left to choose from.
        // Avoiding a draw, a block-save resets the no-save count too.
        const exempt = (x) => x.pair.some(isSave) || (lossCertain && quietPair(engine, x.pair, player))
                              || (avoidDraw && x.pair.some(isBlockSave));
        const saveScored = scored.filter(exempt);
        const otherScored = scored.filter(x => !exempt(x));
        const topPairs = saveScored.map(x => x.pair).concat(selectFiltered(otherScored, o));
        for (const pair of topPairs) {
            const base = engine.moves.length;
            for (const m of pair) if (!isPass(m)) engine.applyMove(m, false);
            moveKeys.push(pair);
            snapshots.push(o.snapshot(engine));
            outcomeKeys.push(outcomeKey(engine));
            wastes.push(wastesSave(engine, pair, player));
            strands.push(strandsLastPiece(engine, pair, player) || leavesGoalIdly(engine, pair, player));
            while (engine.moves.length > base) engine.undoLastMove();
        }
    }

    if (!moveKeys.length) return drawLegal ? (o.returnScores ? [{ score: drawScore, pair: drawPair }] : drawPair)
                                           : [PASS, PASS];

    // One candidate and no draw to weigh it against: the argmax is already
    // decided, so skip the forward pass -- but run the same tail.
    if (moveKeys.length === 1 && !drawLegal && !o.returnScores) return dedupeSavePair(moveKeys[0]);

    const raw = await score(snapshots);
    let finalScores = Array.from(raw, v => v * SCORE_SCALE);
    const keepOnly = (keep) => {
        if (keep.length === moveKeys.length) return;
        const pick = (arr) => keep.map(i => arr[i]);
        moveKeys.splice(0, moveKeys.length, ...pick(moveKeys));
        outcomeKeys.splice(0, outcomeKeys.length, ...pick(outcomeKeys));
        wastes.splice(0, wastes.length, ...pick(wastes));
        strands.splice(0, strands.length, ...pick(strands));
        finalScores = pick(finalScores);
    };

    // Never pass a die that could still save a piece (see wastesSave).
    {
        const keep = wastes.map((w, i) => w ? -1 : i).filter(i => i >= 0);
        if (keep.length) keepOnly(keep);
    }

    // Never step a last numbered piece off its own goal (see strandsLastPiece),
    // nor any numbered piece when the opponent has nothing to attack (leavesGoalIdly).
    {
        const keep = strands.map((x, i) => x ? -1 : i).filter(i => i >= 0);
        if (keep.length) keepOnly(keep);
    }

    // Match: a drawn game loses us the match (owner, 2026-12-18). (1) Never
    // leave the opponent able to call one. (2) In the last DRAW_WINDOW rounds
    // before they could, work towards a save, which resets the count (the
    // usual case is our own fortress: a full wall, nothing banked for rounds):
    // bank now if any pair does, else keep the pairs with the best chance to
    // bank next turn. The net chooses among what is left.
    if (avoidDraw) {
        // A draw needs 6 rounds on the stalemate clock (started when all of a
        // side's pieces are sealed): press from DRAW_WINDOW rounds before.
        const T = _AG.ENGINE_NO_SAVE_TURNS_FOR_DRAW;
        const press = engine.clockAfterTurn() >= T - DRAW_WINDOW;
        const blockCounts = sealedIn(engine, player);   // see pSaveNextTurn
        const after = moveKeys.map(pr => {
            const base = engine.moves.length;
            for (const m of pr) if (!isPass(m)) engine.applyMove(m, false);
            const c = engine.clockAfterTurn();
            const r = { callable: c >= T, reset: engine.noSaveCountAfterTurn() < 0 && (blockCounts || !pr.some(isBlockSave)), p: 0 };
            if (press && !r.callable && !r.reset) r.p = pSaveNextTurn(engine, player);
            while (engine.moves.length > base) engine.undoLastMove();
            return r;
        });
        const pick = (f) => { const k = after.map((r, i) => f(r) ? i : -1).filter(i => i >= 0);
                              if (k.length) { keepOnly(k); const a2 = k.map(i => after[i]); after.splice(0, after.length, ...a2); } };
        pick(r => !r.callable);
        if (press) {
            if (after.some(r => r.reset)) pick(r => r.reset);
            else {
                const best = Math.max(...after.map(r => r.p));
                if (best > 0) pick(r => r.p >= best - DRAW_P_SLACK);
            }
        }
    }

    // Match, a draw neither decides nor is indifferent (owner, 2026-12-18):
    // a pair after which the opponent could call one is worth at most the
    // draw (they call when it suits them); and if a draw is DRAW_PRESS_PTS
    // below the best pair, work towards a save in the last DRAW_WINDOW rounds
    // as the hard rule does.
    if (softDraw) {
        const T = _AG.ENGINE_NO_SAVE_TURNS_FOR_DRAW;
        if (engine.clockAfterTurn() >= T - DRAW_WINDOW) {
            const press = Math.max(...finalScores) - drawScore >= DRAW_PRESS_PTS / 12 * SCORE_SCALE;
            const blockCounts = sealedIn(engine, player);
            const after = moveKeys.map(pr => {
                const base = engine.moves.length;
                for (const m of pr) if (!isPass(m)) engine.applyMove(m, false);
                const r = { callable: engine.clockAfterTurn() >= T,
                            reset: engine.noSaveCountAfterTurn() < 0 && (blockCounts || !pr.some(isBlockSave)), p: 0 };
                if (press && !r.callable && !r.reset) r.p = pSaveNextTurn(engine, player);
                while (engine.moves.length > base) engine.undoLastMove();
                return r;
            });
            after.forEach((r, i) => { if (r.callable) finalScores[i] = Math.min(finalScores[i], drawScore); });
            if (press) {
                const pick = (f) => { const k = after.map((r, i) => f(r) ? i : -1).filter(i => i >= 0);
                                      if (k.length) { keepOnly(k); const a2 = k.map(i => after[i]); after.splice(0, after.length, ...a2); } };
                pick(r => !r.callable);
                if (after.some(r => r.reset)) pick(r => r.reset);
                else {
                    const best = Math.max(...after.map(r => r.p));
                    if (best > 0) pick(r => r.p >= best - DRAW_P_SLACK);
                }
            }
        }
    }

    // Lost whatever happens: keep only the pairs that bank the most (see
    // opponentWinsNextTurnRegardless). Everything below -- argmax, ties,
    // difficulty, the draw check, a hint's ranking -- then chooses among those.
    if (lossCertain) {
        const n = moveKeys.map(pr => ownSaves(pr, player));
        const most = Math.max(...n);
        keepOnly(n.map((c, i) => c === most ? i : -1).filter(i => i >= 0));
        const quiet = moveKeys.map((pr, i) => quietPair(engine, pr, player) ? i : -1).filter(i => i >= 0);
        if (quiet.length) keepOnly(quiet);
    }

    if (o.returnScores || o._rankOut) {
        const ranked = finalScores.map((s, i) => ({ score: s, pair: moveKeys[i] }));
        if (drawLegal) ranked.push({ score: drawScore, pair: drawPair });
        ranked.sort((a, b) => (b.score - a.score) || cmpPairKey(a.pair, b.pair));
        if (o.returnScores) return ranked;
        o._rankOut.push(...ranked);     // the close-call search's view of this ranking
    }

    let bestIdx = 0;
    for (let i = 1; i < finalScores.length; i++) if (finalScores[i] > finalScores[bestIdx]) bestIdx = i;
    // A draw's true value is exactly 0 in these units (in a match, drawScore).
    // Compared against the true best, not a difficulty-sampled pick, so a lower
    // difficulty never makes the agent resign a game it should not.
    if (drawLegal && drawScore >= finalScores[bestIdx]) return drawPair;

    bestIdx = pickMoveIndex(finalScores, o.difficulty, o.rand);

    // Exact score ties settled canonically, not by enumeration order.
    const top = finalScores[bestIdx];
    const tied = [];
    for (let i = 0; i < finalScores.length; i++) if (finalScores[i] === top) tied.push(i);
    if (tied.length > 1) {
        tied.sort((a, b) => (numberedSaves(moveKeys[b]) - numberedSaves(moveKeys[a])) || cmpPairKey(moveKeys[a], moveKeys[b]));
        bestIdx = tied[0];
    }

    // Among candidates leaving the board in the SAME state, take the one that
    // moves the fewest pieces: the position after the turn is identical and an
    // unused die is worthless once the turn ends, so this is free -- and it
    // stops the agent walking a blank round the rim to save it somewhere else.
    const key = outcomeKeys[bestIdx];
    const same = [];
    for (let i = 0; i < outcomeKeys.length; i++) if (outcomeKeys[i] === key) same.push(i);
    if (same.length > 1) {
        same.sort((a, b) => (pairRelocations(moveKeys[a]) - pairRelocations(moveKeys[b]))
                            || (numberedSaves(moveKeys[b]) - numberedSaves(moveKeys[a]))
                            || cmpPairKey(moveKeys[a], moveKeys[b]));
        bestIdx = same[0];
    }

    return dedupeSavePair(moveKeys[bestIdx]);
}

(function () {
    const api = { selectMovePair, selectFiltered, selectWithCloseCall, ccOutcome, oppFinishProb, opponentNearFinish, lookaheadStats, selfNearFinish, pickMoveIndex, dedupeSavePair,
                  pieceLocs, positionKey, pairRelocations, cmpPairKey,
                  PASS, DRAW, isPass, isDraw, isSave, SCORE_SCALE };
    if (typeof module !== 'undefined' && module.exports) module.exports = api;
    else Object.assign(typeof window !== 'undefined' ? window : self, api);
})();
