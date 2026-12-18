Draw-rule measurements of 2026-12-03 (see CLAUDE.md, Current state). Each script replays recorded
games through train-features-v2's game.py / replay_games.py by wrapping Board.switch_turn.
Run from a checkout of train-features-v2, GOAL_LAYOUT=sum7 for sum7 games:
  streak.py <layout> games/*.json        longest no-save stretch per game, in turns
  callable6any.py <layout> games/*.json  when a 6-round draw becomes callable, is any piece sealed?
  seal.py <layout> games/*.json          turns where one side's pieces are all walled off
  seal_measure.py <layout> games.json out.json   when a draw becomes callable under the old (6 rounds) and seal rules
  fort.py game.json ...                  turn-by-turn account of a fortress game
Scripts write their JSON output to a hard-coded scratch path ($S or a literal): edit before reuse.
