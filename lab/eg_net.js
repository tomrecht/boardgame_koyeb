/* The shipped value net in node (onnxruntime-node), wired exactly as
   local_agent.js wires it in the page: the layout's own net when one is shipped
   (model_<layout>.json sidecar), its endgame table, the patched static data.
   ORT_NODE = path to an onnxruntime-node install (default /home/user/node_ort). */
const fs = require('fs');
const path = require('path');
const { ROOT, staticFor } = require('./eg_common.js');
const ort = require(path.join(process.env.ORT_NODE || '/home/user/node_ort', 'node_modules/onnxruntime-node'));
const enc = require(path.join(ROOT, 'encoder.js'));
const Infer = require(path.join(ROOT, 'infer.js'));
const A = require(path.join(ROOT, 'agent.js'));

async function loadNet(layout) {
    const side = layout && fs.existsSync(path.join(ROOT, 'model_' + layout + '.json'))
        ? 'model_' + layout + '.json' : 'model.json';
    const meta = JSON.parse(fs.readFileSync(path.join(ROOT, side), 'utf8'));
    const sd = staticFor(layout);
    const table = JSON.parse(fs.readFileSync(path.join(ROOT,
        layout ? 'endgame_table_' + layout + '.json' : 'endgame_table.json'), 'utf8'));
    const opts = { features: meta.features, afterstate: !!meta.afterstate, table,
                   scales: meta.input_scales || null };
    // ORT_THREADS=1 for one process per core (default: ORT's own choice)
    const so = process.env.ORT_THREADS ? { intraOpNumThreads: +process.env.ORT_THREADS, interOpNumThreads: 1 } : {};
    // NET_ONNX: a two-output file (lab/match/export_head.py) in place of the shipped one
    const session = await ort.InferenceSession.create(process.env.NET_ONNX || path.join(ROOT, meta.onnx), so);
    async function score(snaps, player) {
        const encoded = snaps.map(s => enc.encode(sd, s, player || s.current_player, opts));
        const out = await session.run(Infer.collate(ort, encoded));
        return Array.from(out[session.outputNames[0]].data);
    }
    /* The outcome head's 26 probabilities (margin -12..12, then draw), or null. */
    async function outcome(snaps, player) {
        if (!session.outputNames.includes('outcome')) return null;
        const encoded = snaps.map(s => enc.encode(sd, s, player || s.current_player, opts));
        const out = await session.run(Infer.collate(ort, encoded));
        const L = out.outcome.data, res = [];
        for (let i = 0; i < snaps.length; i++) {
            const z = Array.from(L.slice(i * 26, i * 26 + 26)), mx = Math.max(...z);
            const ex = z.map(x => Math.exp(x - mx)), t = ex.reduce((a, b) => a + b, 0);
            res.push(ex.map(x => x / t));
        }
        return res;
    }
    return { sd, meta, score, outcome, source: meta.source };
}

const W = JSON.parse(fs.readFileSync(path.join(ROOT, 'heuristic_weights.json'), 'utf8'));

/* The app's own choice for the side to move (local_agent.selectMoves). */
async function choose(net, e, opts = {}) {
    const player = e.currentPlayer;
    const moves = e.getValidMoves();
    if (!moves.length) return null;
    return A.selectMovePair(e, W, moves, player, Object.assign({
        difficulty: 1.0,
        snapshot: (eng) => eng.snapshot(),
        score: async (snaps) => net.score(snaps, player),
    }, opts));
}

module.exports = { loadNet, choose, W };
