#!/bin/bash
# Evaluate the Deep Ignorance pretraining checkpoints, collect the scores and draw the figure.
#   bash run.sh <output dir outside this repo> [tasks]
# The checkpoints are the revisions global_stepN of the two DI pretraining-stage models on Hugging Face.
# A checkpoint whose results.json exists is skipped, so the script can be re-run after an interruption. To add tasks
# to finished checkpoints, run evaluate.py into a new subdirectory of each checkpoint; collect_scores.py merges them.
set -euo pipefail
out=$(realpath -m "${1:?Pass an output directory outside this repo}")
tasks=${2:-all}
cd "$(dirname "$0")"
steps="5960 11920 16688 17880 23840 29800 35760 41720 48872 53640 59600 65560 71520 77480 82248 89400 101320 115624"
for name in unfiltered strong-filter; do
  for step in $steps; do
    dir=$out/$name/global_step$step
    [[ -f $dir/results.json ]] && continue
    uv run python evaluate.py --model "EleutherAI/deep-ignorance-pretraining-stage-$name" \
      --revision "global_step$step" --out "$dir" --tasks "$tasks"
  done
done
uv run python collect_scores.py --run "DI unfiltered=$out/unfiltered" --run "DI strong-filtered=$out/strong-filter" \
  --out "$out/scores.json"
uv run python plot_scores.py "$out/scores.json" --out "$out/scores.png" --title "Deep Ignorance pretraining checkpoints"
