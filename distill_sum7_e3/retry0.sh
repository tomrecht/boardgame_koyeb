#!/bin/zsh
# 2026-12-02 (2nd try): collect the abandoned retry runs, replay what is missing at par 4, resume.
cd /Users/tomrecht/quahuru-train
export PATH=/opt/homebrew/bin:$PATH GOAL_LAYOUT=sum7
.venv/bin/python -u distill_sum7_e3/collect0.py >> distill_sum7_e3/run.log 2>&1 || exit 1
exec zsh distill_sum7_e3/run.sh
