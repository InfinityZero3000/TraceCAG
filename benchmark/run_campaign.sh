#!/bin/zsh
# Leave this running for the whole campaign. It keeps the Mac from sleeping on its own (caffeinate), restarts the daemon
# if it dies, and serves the UI at http://127.0.0.1:8780 . The daemon opens each day's session by itself after 00:05 UTC.
#   ./benchmark/run_campaign.sh                           # real run
#   ./benchmark/run_campaign.sh --simulate --speed 3000   # see the UI with no quota spent
# caffeinate -ims: no idle or system sleep while the daemon lives (the display may still turn off). Closing the lid
# still sleeps a MacBook; the daemon survives that and catches up on wake (see CLAUDE.md §4c).
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH="$(cd .. && pwd):$PWD"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
mkdir -p reports/campaign "$MPLCONFIGDIR"
trap '' HUP                      # closing the Terminal window must not stop a 10-day run (inherited by the daemon)
trap 'echo stopped; exit 0' INT TERM
while true; do
  caffeinate -ims ../venv/bin/python -m benchmark.campaign start --port 8780 --already-used-today "${ALREADY_USED_TODAY:-150000}" "$@" >> reports/campaign/daemon.log 2>&1
  rc=$?
  if (( rc == 73 )); then
    echo "$(date -u +%FT%TZ) another campaign daemon already owns port 8780; this launcher is stopping" >> reports/campaign/daemon.log
    exit 0
  fi
  echo "$(date -u +%FT%TZ) daemon exited with $rc; restarting in 30s" >> reports/campaign/daemon.log
  sleep 30
done
