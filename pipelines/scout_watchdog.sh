#!/usr/bin/env bash
# Auto-relaunch watchdog for the scout datagen run.
#
# A shard whose COMSOL engine dies (OOM / transient) aborts cleanly via the
# circuit breaker but does NOT restart itself, so an unattended multi-day run
# would silently drop to fewer shards (we once lost ~9 h of one shard this way).
# This loop periodically re-runs the *idempotent* launcher: live shards are
# left alone, dead-but-unfinished shards are resumed from their checkpoints.
# It exits once every shard has logged FINISHED.
#
# Usage:  nohup/setsid pipelines/scout_watchdog.sh [ROOT] [INTERVAL_SEC] &
set -u
REPO="/home/mk-hmoud/pcf-spr-ml"
ROOT="${1:-data/scout_prod}"
INTERVAL="${2:-600}"
MAXJVM="${3:-7.0}"   # recycle a shard whose COMSOL JVM RSS exceeds this many GB
cd "$REPO" || exit 1
export PATH="$HOME/comsol64/multiphysics/bin:$PATH"

LOG="$ROOT/watchdog.log"
PIDFILE="$ROOT/watchdog.pid"

# Refuse to start a second watchdog on the same root.
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE" 2>/dev/null)" 2>/dev/null; then
  echo "watchdog already running (pid $(cat "$PIDFILE")) on $ROOT" >&2
  exit 1
fi
echo $$ > "$PIDFILE"
trap 'rm -f "$PIDFILE"' EXIT INT TERM

LAUNCH=(.venv/bin/python -m pipelines.scout_parallel launch
        --root "$ROOT" --mph data/models/tier1_hex_solidcore_pml.mph
        --n-geom 1024 --shards 3 --cores-per-shard 4
        --sampling stratified --seed 42 --per-shard-ram-gb 6.5 --force)

echo "[$(date '+%F %T')] watchdog start (pid $$, interval ${INTERVAL}s, root $ROOT)" >> "$LOG"
while true; do
  nshard=$(ls -d "$ROOT"/shard* 2>/dev/null | wc -l)
  nfin=$(grep -l FINISHED "$ROOT"/shard*/run.out 2>/dev/null | wc -l)
  if [ "$nshard" -gt 0 ] && [ "$nfin" -ge "$nshard" ]; then
    echo "[$(date '+%F %T')] all $nshard shards FINISHED -> watchdog exit" >> "$LOG"
    break
  fi
  # Reclaim memory: a COMSOL JVM cannot restart in-process, so kill any shard
  # whose JVM has bloated past MAXJVM GB; the launcher below relaunches it fresh.
  rec=$(.venv/bin/python -m pipelines.scout_recycle --root "$ROOT" --max-jvm-gb "$MAXJVM" 2>&1)
  if echo "$rec" | grep -q "recycle"; then
    echo "[$(date '+%F %T')] $rec" | sed 's/$//' >> "$LOG"
  fi
  out=$("${LAUNCH[@]}" 2>&1)
  if echo "$out" | grep -q "launched pid"; then
    {
      echo "[$(date '+%F %T')] relaunched dead shard(s):"
      echo "$out" | grep "launched pid" | sed 's/^/    /'
    } >> "$LOG"
  fi
  sleep "$INTERVAL"
done
