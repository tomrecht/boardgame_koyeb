# Quahuru: plan of action (written 2026-11-10)

From the 2026-11-10 review session. Numbers quoted here come from CLAUDE.md,
ARCHIVE.md and `train-features-v2`'s CLAUDE.md; nothing in this file was newly
measured. Not shipped (not in `build_web.py`'s list).

## Where things stand

- **Single-game strength is near a plateau on the current method.** Small
  distillation rounds are level on both layouts, rollout teachers (2-4 plies) are
  no better than the one-ply search labels, weight averaging and a 128-wide net
  gained little, deeper search came out null twice.
- **One open lead:** on sum7 the close-call search still beats the shipped net by
  +0.118 pts/game (95% CI +0.054..+0.182), so that teacher is not used up there.
  Round 4 (2,000-game rounds) is set up on the work iMac; no result on the branch
  yet.
- **Luck is about 88% of outcome variance; the first player is ahead by about
  +0.28 pts** (layout comparison, pass 2).
- **The sum7 net shipped without a recorded promotion checklist.** The prefilter
  scales, difficulty knots and hand-rule checks on file are for cand13 on the
  original numbering.

## Order of work

| # | Step | Effort | Depends on |
|---|---|---|---|
| A1 | Promotion checklist on the sum7 net | 1 day, GitHub | - |
| A2 | Read sum7 round 4; ship if it clears | hours | round 4 finishing |
| A3 | Total the games ever trained on | 1 hour | - |
| A4 | Parity fixtures and replay in CI | half a day | - |
| B1 | Luck-adjusted confirm matches as default | 1-2 days | - |
| B2 | Fixed sum7 panel for final checks | half a day | - |
| C1 | Exploiter run | about one distillation round | B1 |
| C2 | Luck-adjusted returns as value target | offline check 1 day, then one round | B1 |
| C3 | Transformer teacher | 1-2 weeks | C1 or C2 showing headroom |
| D | Match awareness, round 2 (draws + outcome head + match layer) | about 1.5 weeks | - (parallel); step 0 started 2026-12-18 |
| E1 | Easy levels that think shallower, not noisier | 2-3 days | A1 |
| E2 | Five first-time players | owner | - |
| E3 | Android package on sum7 | DONE 2026-11-09 (owner) | - |
| F | Game-design experiments | owner's call | - |

A and B first: they are cheap and everything later is judged with them. C and D
are independent of each other. D is the item most likely to show up in play.

## A. Housekeeping

**A1. Promotion checklist on the sum7 net** -- DONE 2026-11-10 except the
prefilter refit (needs sum7 self-play positions; work iMac) and the Easiest-knot
decision; results in CLAUDE.md under the checklist.
**(Original plan) A1. Promotion checklist on the sum7 net** (`GOAL_LAYOUT=sum7`, net
`distill_sum7/cand_13`; steps as in CLAUDE.md "PROMOTION CHECKLIST").
1. `offgoal_probe.py`.
2. `filter_probe.py`: keep-rate and deep-check cost of the prefilter. If the
   cost's CI clears 0, refit (`prefilter_fit.py extract 2` / `cv2` / `final2`),
   then `filter_ab.py` and a GitHub match with `SCALES_A` / `SCALES_B`.
   The scales are per layout from then on; `heuristic_weights.json` needs a
   per-layout `component_scale` if they differ.
3. `rule_probe.py`: the three hand rules on vs off.
4. Difficulty knots: `remote_play('difficulty', ...)` with
   `LEVELS=0.65,0.74,0.80,0.93,1.0`. Decide then whether Easiest drops to 0.60
   (it measured 9%, not the intended 4%, on cand13).
5. The close-call gauge is done (+0.118). `calib_bench` is skipped: its 559
   positions are original-layout games.

**A2. sum7 round 4.** When `sum7_r4_RESULT.txt` lands: if the final match's CI
clears 0, ship the exported `model_sum7.json` + hashed .onnx (sw.js SHELL entry,
CACHE bump, `REC_MODEL_TAG`, playout workflow asset), then re-run A1 steps 1-3
on the new net. If level, the search teacher is used up on sum7 too; C becomes
the only route to more strength.

**A3. Count the games.** Total self-play and labelled games per lineage from the
run logs. Under roughly 100,000 in all, a from-scratch run at 10-50x scale is a
real option (see C4); well above it, it is not.

**A4. CI.** -- DONE 2026-11-10 (`.github/workflows/ci.yml`, on the session branch
until merged; details in CLAUDE.md).
(Original plan) A workflow on push to `main` / `testing` running `build_web.py`,
`agent_test.js`, `features_v2_test.js`, the lookahead and last-piece fixtures,
and `replay_games.py` on a small committed sample of games. The three engines
have diverged at least three times, each found by accident.

## B. Measurement

**B1. Luck-adjusted confirm matches.** `layout_play.py` already computes luck per
turn (thrown roll's value minus the mean over 21 rolls) and cut the skill CI from
+-0.089 to +-0.052, at about 120 core-seconds a game.
- Add it to `confirm_match.py` behind `LUCK=1`, plus a cheap variant whose 21
  values come from a one-ply look instead of the full agent.
- Check: replay a finished match's seeds (sum7 cand_13 vs distill_cand13, seeds
  204M, raw +0.148). The adjusted mean must sit inside the raw CI; mean luck per
  turn must be about 0.
- Adopt whichever variant gives the largest (variance cut) / (cost increase),
  if above 1.5. Otherwise keep raw scoring.

**B2. Panel.** `panel_gate.py` exists. Members for sum7: `distill_sum7` cand_7
(round 1), cand_13 (round 2), cand_22 (round 3), distill_cand13 playing sum7, and
the heuristic player. Used for final checks before shipping, not per iteration.

## C. Strength

**C1. Exploiter.** A copy of the champion trained only to beat the frozen
champion.
- Build on `league_run.py`: every generation game is exploiter vs frozen
  champion (`LEAGUE_FRAC=1.0`, panel = champion), opening exploration on, only
  the exploiter's positions trained on, close-call labels as in `distill_run.py`.
- Three or four rounds of 2,000 games on GitHub, training on the work iMac.
- Test: exploiter vs champion, 2,000 pairs, luck-adjusted.
- If it wins by a clear margin: check it on the panel. If it holds there it is
  simply a better net and ships; if it only beats the champion, mix its games
  into a champion training round and confirm the new champion against the old
  one, the exploiter and the panel.
- If it cannot win: record that as the first outside evidence the champion is
  near its ceiling, and stop spending on C except the cheap check in C2.

**C2. Luck-adjusted returns as the value target.** Today's value targets are
mostly raw outcomes (lambda 0.9). Target for the position at turn t becomes the
final margin minus the sum of luck from t onward (signed for the mover).
- Offline check first, on games that already carry per-turn luck (the layout
  comparison's pass-2 sum7 games, if the trajectories are still on the work
  iMac): SD of (target - net value) for both targets. Go on only if the
  luck-adjusted SD is under half.
- Then two arms from the same champion on the same 2,000 games: current targets
  vs luck-adjusted, same close-call labels. 2,000-pair confirm of each vs the
  parent, and head to head.

**C3. Transformer teacher.** Only if C1 or C2 shows there is headroom.
- 94 tile tokens + 24 piece tokens + 1 global token, 192-256 wide, 8 layers,
  4-6M parameters; attention bias learned from route distance between tiles;
  attention pooling; an extra output for the final-margin distribution.
  Offline only: no JS twin, no phone check.
- Train on the pooled sum7 label files, no new games.
- Test 1: held-out fit (ranking correlation, top-1) against the 64-wide net
  warm-started and trained on the same full data.
- Test 2, if it fits better: inside the same search vs the shipped net, 2,000
  pairs. Pass = it wins by more than the close-call gauge.
- If it passes, it labels games and the phone net is distilled from it with the
  existing loop.

**C4. Scale (conditional on A3).** A from-scratch afterstate run with tens of
times more games than any round so far, generation on GitHub. Not specified
further until the count is known.

## D. Match awareness, round 2 (owner, 2026-12-18)

**What prompted it.** The computer is match-unaware. Visible case: in the last game
of an N-games match, behind, it holds a fortress (a full wall on a goal pair),
saves nothing for rounds, and the opponent calls the draw that wins them the
match. A real player also weighs what a draw is worth in earlier games and, in
either format, how much they need to win by.

**Round 1 (2026-11-11, shelved):** equity table + a margin-spread lookup fitted on
self-play: 6-game matches 49.0% (95% CI 47.7..50.4), race to 21 50.1%
(48.2..52.0). The spread model could not tell risky from safe moves of equal value;
a frozen-trunk spread head was no better (near-equal moves' spreads differed by
0.017 pts). The untried route was a spread target trained into the whole net.
`match.js` (equity tables for both formats, ties included) is kept from it.

**Stopgap rule (on main since 2026-12-18, ON PROBATION; CLAUDE.md has it):**
games mode, last game only. If a drawn game wins the mover the match, call it at
once; if it loses it, never call one, never leave the opponent able to, and in
the last 3 rounds before they could, bank if any pair does, else keep the pairs
with the best chance to bank next turn. Race mode: no change (a draw there scores
nothing and never decides the match). CLAUDE.md "MATCH AWARENESS, BASIC" has the
details and the stub-net check.

**Draw rule changed first (2026-12-18, on probation):** a draw needs a sealed piece at 6
rounds, or 15 rounds regardless. Steps 1-2 use this rule (train-features-v2's game.py has it).

**Both match formats throughout.** N games by total score: a game can be the last,
a draw there can decide the match, earlier draws use up a game (good for the
leader); ties by games won, then two more games or a drawn match. Race to a
target: no last game, a draw delays and passes the start (first player's edge
~+0.28 pts), and the margin matters most (at 18-15 in a race to 21 a win by 3 ends
it, by 12 is no better).

### Steps

0. **Training branch on the 6-round draw rule.** `game.py`
   `NO_SAVE_TURNS_FOR_DRAW` 10 -> 6, so self-play, labels, playouts, arenas and CI
   replays play the rule the game plays. The net's no-save INPUT scale stays /10
   (every current net was trained on it; new runs warm-start from them; the app's
   features_v2.js needs no change). Started 2026-12-18.
1. **Test set + baseline (about 1 day, GitHub).** Stalled / fortress positions
   (self-play with the no-save count at 0-5, plus owner's three fortress draws of
   2026-12-03, `lab/draws/`), in both formats at several score states. One side
   needs to avoid a draw, the other calls it whenever it can. Play out many times
   with the stopgap rule on and off: draw rate and match-win rate. If the rule
   already brings fortress draws near zero, the draw part stops here.
2. **Outcome head (3-5 days).** A second output beside the value: P(a draw becomes
   callable before the game ends) and the chances of each final margin -12..+12 if
   play goes on (25 classes). Labels from playouts with the fast one-ply policy,
   run to the end with nobody calling a draw, recording whether a draw became
   callable and the final margin; many per position. Data: generated stalls plus a
   large share of ordinary positions. Frozen trunk first (cheap; tells whether the
   net already separates moves), then the whole net if needed, gated by a match
   showing normal play no worse. Must beat a lookup baseline (no-save count, seal
   on the board).
3. **Match layer (about 1 day).** In a match, a move's value = P x (match equity
   after a draw) + (1 - P) x sum over margins of q(m) x equity(m), from `match.js`'s
   tables. Outside a match nothing changes. Keep the two exact rules (never leave
   the opponent a callable draw when a draw loses the match; call it at once when
   it wins it). Python twin + JS = Python fixture.
4. **Measure (about 2 days, GitHub).** The test set (rule vs rule + head); whole
   matches in both formats vs today's agent, 5,000 each, match wins counted per
   format; whether the margin chances separate near-equal moves better than 0.017.
   If the margin part does not help, keep only the draw part.
5. **Ship.** ONNX with two outputs; the sidecar says so and infer.js reads the
   second output only then (older nets fall back to the rule); stage on `testing`.

### Progress (overnight 2026-12-18, session branch `claude/laughing-fermi-96l549`; nothing on main)

**Design change: 26 classes, and a game ENDS when a draw becomes callable.** A
fortress played on with nobody calling often never ends, so "the margin if play
goes on" does not exist there; and the match is zero-sum, so whenever a draw is
callable one side prefers it and calls it. So the head predicts one of 26
outcomes: final margin -12..+12 (no draw), or "a draw becomes callable" -- exactly
what the match layer needs (draw entry = the match table's value of a drawn game).

**Step 1 done.** Test set: 216 sealed turn starts with 2-5 no-save rounds from
owner's sum7 games (179 games; private, scratchpad only -- never committed or
sent to GitHub). Each played out 4x per side with that side BEHIND in the
match's last game (a draw loses it; the opponent, stake +1, calls one at once),
common dice per arm (`lab/fort_play.js`). 3,456 playouts:

        arm      win    draw   loss
        plain   42.3%  13.9%  43.8%     (behind side match-unaware)
        rule    45.7%   0.5%  53.8%     (today's stopgap, stake -1)

Rule - plain: draws -13.4 pts, **wins +3.4 (95% CI +1.2..+5.6, clustered by
position)**. Draws at n0 = 2/3/4/5 rounds: plain 7.5/11.1/28.6/51.0%, rule
0.0/0.2/2.2/3.1%. Most avoided draws become losses, not wins: the stopgap stops
the draw but does not find the way out.

**Step 2 done (frozen trunk).** Labels: `lab/match/outcome_selfplay.py` (GitHub
run 50248862364): 3,000 self-play games with the shipped sum7 net (app config),
each stall (seal + 1-5 rounds) branched 4x with fresh dice plus 1 FORCED-BREAK
branch (the first 2 turns play the best pair that leaves fewer pieces sealed) --
17,270 games, 650,403 afterstates, 4.8% ending in a callable draw (21% of
stalls). The trunk output is stored per record, so the head fits in minutes
(`outcome_head.py`, 64-unit MLP, split by game family, 127k held out):

        26-class NLL           head 1.771     class prior 2.105
        P(draw) Brier          head 0.0347    lookup (rounds, seal) 0.0401
          in stalls            head 0.105     lookup 0.142
        margin | no draw NLL   head 1.719     net value as Gaussian 1.834

It beats the lookup baseline clearly. Its mean margin correlates with the result
about as well as the value does (0.568 vs 0.579): the gain is in the shape and the
draw chance, not the mean. Exported with the net as one two-output ONNX
(`export_head.py`; value output bit-identical in node): `lab/match/two_head1.onnx`
(lab only, the app does not load it).

**Step 4, fortress set: the head adds nothing over the rule.** First cut
(argmax of the head's P(win) over all candidates): 27.8% wins vs the rule's
51.2% on the first 209 playouts -- the head ranks candidates noisily (its mean
margin correlates 0.5-0.9 with the value across one position's candidates) and
the argmax finds its errors. Value-anchored (`head_layer.js`: the value keeps
the mean, candidates within a window of the best value, plain pick kept unless
beaten by a threshold), half the set (432 paired playouts each, same dice):

        draw-only (head P(draw), Gaussian margins; window 0.5, thresh 0.02)
                  win 41.4% vs rule 42.6%: -1.2 pts (95% CI -3.8..+1.4)
        full head (window 0.25, thresh 0.05)
                  win 41.0% vs rule 42.6%: -1.6 pts (95% CI -5.4..+2.2)

Overrides change the playout in ~30-40% of cases and net to zero. With the
frozen trunk the head cannot find the way out of a fortress any better than the
value; the stopgap rule's +3.4 is all there is from this route.

**Whole matches (draw-only variant; A = rule + head layer vs B = rule only, colour-swapped pairs).**
6-game matches, all 2,000 (GitHub run 50272930495): **A wins 50.4% (95% CI
49.6..51.3)**; A's pick differed from B's on 573 of 351,961 turns (0.2%) -- the
layer almost never acts in whole matches; 280 draws were called in them. Race to 21 (run 50272950363; 1,300 matches -- some shards hit the 6-hour job
limit): **A wins 50.3% (95% CI 49.7..50.9)**; picks differed on 147 of 636,875 turns.

**Verdict (2026-12-18): the frozen-trunk head adds nothing** -- not in fortresses,
not in whole matches of either format. Keep the stopgap rule (on main, on
probation). Not pursued without owner's go-ahead: fine-tuning the whole net with
the head (the only route left that could teach the trunk the way out of a
fortress). `fort_play.js` arm `head` (rule + pick the pair with the
highest head P(win) when it beats the rule's pick by > 0.01); whole matches
(`match_play.js AWARE=head`, A = rule + head layer vs B = rule only, both
formats, 2,000 matches each, GitHub runs 50269481364 games-6 / 50269500315
race-21). `match_play.js` now runs the draw rule (round 1's harness never let
a draw happen).

### Why these choices

- **An outcome head, not match-score inputs.** The value, and so all normal play,
  stays as it is; one set of labels whatever the match; the net predicts how this
  game ends and the match rules say what each ending is worth (as backgammon
  programs do). A match-score input would make the net learn every match state
  from rare examples, with labels that conflict across states.
- **Label "draw becomes callable", not "draw is called".** Calling is a match
  decision; becoming callable is a fact about the position.
- **Playout labels, not the exact2 teacher.** A draw arrives 6 rounds (12 turns)
  out; the teacher sees two turns.
- **Generated positions mixed with ordinary ones.** Stalls are rare in play (a draw
  was callable at 6 rounds in 13 of owner's 365 games), and the head must not see
  draws everywhere.
- **Equity units, not margin units.** With the margin chances the layer counts
  match-win chance directly; no made-up value for a draw.
- **Keep the exact rules.** Certainties from the rules need no estimate.
- **Expected gain is small overall** (round 1's matches were level), concentrated
  in fortress / last-game spots and in races near the target.

## E. Players

**E1. Easy levels that think shallower.** Today's lower levels are the full net
with sampling noise. Replace noise at the bottom of the slider with real
handicaps: the heuristic player alone, then the fast one-stage selection (the
full agent beats it by about +1.5 pts/game), then full strength; lookahead and
hand rules off at the low end. Re-space the knots with the `difficulty` match
mode, then owner's feel. An imitation net is not planned: the only recorded human
is an expert, and beginners' games are deliberately not collected.

**E2. Five first-time players.** Owner watches five people who have never seen
the game do the tutorial and one game: where they stop, what they tap that does
nothing, whether they finish. No instruction during it.

**E3. Android package.** Done 2026-11-09 (owner rebuilt it on sum7).

**E4. Two players on two devices (possible later addition; discussed 2026-11-12,
nothing built).** Two humans on one device already works (both sides human).
- *Step 1, play a friend by link or code (about a week, mostly client).* No
  accounts. "Play a friend" makes a room and a link (`quahuru.com/?g=K7PQ4`) for
  the share sheet; the same five characters are a code for "Join game". Room
  locks at two players and stays open for rematches.
  - Relay: a Worker script with one Durable Object per game, a WebSocket to each
    player (the site is assets-only today). Every multiplayer app relays through
    a server; phones cannot reach each other directly over the internet, and
    peer-to-peer (WebRTC) still needs a server and fails on some networks.
  - Dice, rack shuffle and coin flip come from the room, not local `Math.random`.
  - Client: a "remote" player type beside `isAI`. `_inputLocked`, `applyMovePair`
    and the recorder's move strings (`"7>5.4"`, `"7>s"`, `"o7>b"`) are most of
    it. Reconnect by replaying the room's move log (as Resume does). Waiting
    state, opponent-left notice, resign, rematch; hints off.
  - Open choices: half-moves live (preferred; undo must be sent too) or whole
    turns; server legality check with `engine.js` or only a per-turn fingerprint
    compare (enough for friends); single games first or matches.
  - Also: `privacy.html` and the Play data-safety form (moves pass through a
    server, nothing kept); register quahuru.com links to the Android app so a
    tapped link opens the app; new package; Koyeb cannot host the room, so
    `testing` must talk to one on Cloudflare; test on two phones (latency,
    dropped connection, backgrounded tab).
- *Step 2, only if people play each other: friends list and invites (1-2 more
  weeks).* Sign-in (Google Play Games on Android), stored friends, push
  notifications; same relay underneath. We would then hold identities.
- *Extra: same-room play with no internet* (Android nearby devices; native
  plugin, app only).
- *Not planned:* strangers / matchmaking (accounts, ratings, moderation, and the
  shipped net is an expert cheating engine); correspondence play.

## F. Game design (owner's call; none started)

Tested the same way: full strength vs the handicapped agent under each variant,
luck-adjusted, and see whether the skill gap widens (today about +1.5 pts).
- Dice deck: each player draws rolls from a shuffled deck of the 36
  combinations. Playable by today's net.
- Choosing which rack piece enters. Needs retraining.
- A decision in the numbered endgame (2 points for a saved numbered piece, or
  voluntary blanking at a cost). Needs a new net and tables.
- Doubling cube; longer default matches. No change to moves.
- First-player edge (+0.28 pts): matches already alternate starters; a single
  game could give the second player compensation.

## Dropped, with the reason on file

- Wider or deeper version of the same net: the 128-wide test gained little, depth
  nothing.
- Rollout teachers: two rounds, no better than search labels.
- More small distillation rounds: level on both layouts.
- Weight averaging, play-time ensembles: flat on this lineage.
- Policy head and tree search: the prefilter costs about 0.06 pts/game, and
  deeper search was null twice.
- More auxiliary heads: the July gain washed out.
- Endgame-solver labels: the loss they fix is about 0.003 pts/game.

## Decisions needed from owner

1. Easiest level: keep at 9% or lower the knot (after A1 step 4).
2. Whether to spend on C at all if the exploiter fails.
3. Whether E1 replaces the current slider behaviour or sits beside it.
4. Which, if any, of F to try.
