/* The side holding a seal must break its own wall when a drawn game loses it the
 * match (owner's game 8b0b5a36, 2027-01-01: the computer passed into the draw).
 * Black's whole army walls in white's last two; 3 rounds on the stalemate clock.
 * A stub net that always likes the unmoved board best, so only the rule can
 * make it move. */
const path = require('path');
const R = path.join(__dirname, '..');
const { staticFor, engineFrom } = require(path.join(R, 'lab', 'eg_common.js'));
const A = require(path.join(R, process.env.AGENT || 'agent.js'));
const W = require(path.join(R, 'heuristic_weights.json'));
const STATE = {"pieces": [["black", 1, "saved", -1], ["black", 2, "tile", 4], ["black", 3, "saved", -1], ["black", 4, "tile", 24], ["black", 5, "tile", 13], ["black", 6, "tile", 13], ["black", 7, "tile", 4], ["black", 8, "saved", -1], ["black", 9, "saved", -1], ["black", 10, "tile", 24], ["black", 11, "saved", -1], ["black", 12, "saved", -1], ["white", 1, "saved", -1], ["white", 2, "tile", 14], ["white", 3, "saved", -1], ["white", 4, "saved", -1], ["white", 5, "tile", 14], ["white", 6, "saved", -1], ["white", 7, "saved", -1], ["white", 8, "saved", -1], ["white", 9, "saved", -1], ["white", 10, "saved", -1], ["white", 11, "saved", -1], ["white", 12, "saved", -1]], "occupancy": {"4": [["black", 2], ["black", 7]], "13": [["black", 5], ["black", 6]], "14": [["white", 2], ["white", 5]], "24": [["black", 4], ["black", 10]]}, "racks": {"white_unentered": [], "black_unentered": [], "white_saved": [1, 6, 3, 8, 9, 4, 10, 11, 12, 7], "black_saved": [1, 8, 12, 9, 3, 11]}, "dice": [[1, false], [5, false]], "current_player": "black", "stages": {"white": "midgame", "black": "midgame"}, "first_move": null, "draw_called": false, "no_save_turns": 3, "seal_start": 0, "half_turns": 0};

async function pick(drawValue) {
    const e = engineFrom(staticFor('sum7'), JSON.parse(JSON.stringify(STATE)));
    const occ = (x) => x.pieces.map(p => p.tile).join();
    const home = occ(e);
    return A.selectMovePair(e, W, e.getValidMoves(), 'black', {
        difficulty: 1, drawValue, snapshot: occ, score: async (s) => s.map(k => k === home ? 0.1 : 0) });
}
(async () => {
    const isBlock = (m) => m.piece && m.dest === 0;
    const moved = (p) => p.some(m => m.piece) && !p.some(isBlock);
    const lose = await pick(-12), none = await pick(null);
    const ok = moved(lose) && !none.some(m => m.piece);
    console.log(ok ? 'draw avoidance: breaks its own wall' : 'FAIL ' + JSON.stringify({ lose, none }));
    process.exit(ok ? 0 : 1);
})();
