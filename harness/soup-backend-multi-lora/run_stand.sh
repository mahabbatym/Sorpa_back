#!/usr/bin/env bash
# Backend track stand. Usage: bash run_stand.sh <solution_dir> <out_dir>
# Starts the solution with `bash run.sh`, waits up to 5 minutes for http://127.0.0.1:8000, replays the four
# scenarios, runs the isolation checks (seed from $ISO_SEED, 4242 by default), stops the solution, scores quality and prints the results table.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SOL=$(cd "$1" && pwd)
mkdir -p "$2" && OUT=$(cd "$2" && pwd)
setsid bash -c "cd '$SOL' && exec bash run.sh" > "$OUT/solution.log" 2>&1 &
SVC=$!
stop() { kill -TERM -- -"$SVC" 2>/dev/null; sleep 5; kill -KILL -- -"$SVC" 2>/dev/null; }
trap stop EXIT
t0=$(date +%s)
until curl -sf http://127.0.0.1:8000/v1/stats > /dev/null; do
  sleep 2
  if [ $(( $(date +%s) - t0 )) -gt 300 ] || ! kill -0 "$SVC" 2>/dev/null; then
    echo "solution not ready within 5 minutes; see $OUT/solution.log"; exit 1
  fi
done
echo "ready after $(( $(date +%s) - t0 )) s" | tee "$OUT/ready.txt"
python "$HERE/stand_drive.py" --reference "$HERE/reference.json" --out "$OUT/drive" 2>&1 | tee "$OUT/drive.log"
python "$HERE/stand_isolation.py" --phase train --seed "${ISO_SEED:-4242}" --out "$OUT/iso" 2>&1 | tee "$OUT/isolation.log"
stop
trap - EXIT
python "$HERE/stand_quality.py" --drive "$OUT/drive" --reference "$HERE/reference.json" 2>&1 | tee "$OUT/quality.log"
python "$HERE/stand_isolation.py" --phase eval --out "$OUT/iso" 2>&1 | tee -a "$OUT/isolation.log"
python "$HERE/stand_score.py" --drive "$OUT/drive" --isolation "$OUT/iso" | tee "$OUT/score.md"
