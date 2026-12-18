Draw-rule measurements of 2026-12-03 (see CLAUDE.md, Current state). Each script replays recorded
games through train-features-v2's game.py / replay_games.py by wrapping Board.switch_turn.
Run from a checkout of train-features-v2, GOAL_LAYOUT=sum7 for sum7 games:
  streak.py <layout> games/*.json        longest no-save stretch per game, in turns
  callable6any.py <layout> games/*.json  when a 6-round draw becomes callable, is any piece sealed?
  seal.py <layout> games/*.json          turns where one side's pieces are all walled off
  seal_measure.py <layout> games.json out.json   when a draw becomes callable under the old (6 rounds) and seal rules
  fort.py game.json ...                  turn-by-turn account of a fortress game
Scripts write their JSON output to a hard-coded scratch path ($S or a literal): edit before reuse.

## seal_variants.py (2026-12-18): three versions of the seal rule

Owner's games (sum7 930, original 653): first turn a draw would be callable under
today's rule (6 rounds + a seal NOW), "reset" (a round without a seal resets the
clock) and "start" (a seal starts the clock; only a save stops it). today = reset
in every game (sum7 8, original 2). start adds 3 sum7 games: 5a72237d and 6f55bf35
(seal held through rounds 4-5, opened just before round 6: today's loophole) and
6780d866 (a seal of 3 turns right after a save, then 5 open rounds; it ended in a
called draw under the old plain rule). No game reached the 15-round backstop.

## seal_last.py (2026-12-18): which seals count

Sealing a side's LAST piece, or its last piece off a goal: never happened in any
of owner's games (0 / 1,583) -- every fortress sealed TWO pieces (owner's last
two, by the computer's four). "ALL of a side's unsaved pieces sealed (rack
empty)" picks out exactly the fortresses: sum7 5 games with today's clock (all
5 ended in called draws), 7 with the 'start' clock (+ 5a72237d, 6f55bf35, the
open-before-round-6 loophole); original layout 1. It drops every midgame seal
(eaab6a06, d9c5af0a, 02c9b9c0, 6780d866).
