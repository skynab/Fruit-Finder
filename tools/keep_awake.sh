#!/bin/bash
# Keep this Mac from sleeping (macOS; uses the built-in `caffeinate`).
#
#   tools/keep_awake.sh                  until Ctrl+C
#   tools/keep_awake.sh 2h               for a while: 90m, 2h, 3600 (seconds)
#   tools/keep_awake.sh -- CMD ARGS...   while a command runs, e.g. a training run
#   tools/keep_awake.sh -d ...           also keep the display on
#
# Stops idle sleep (and system sleep while on power). Closing the lid on battery still
# sleeps the Mac.
set -euo pipefail

flags=-ims
if [ "${1:-}" = "-d" ]; then
    flags=-dims
    shift
fi

if [ "${1:-}" = "--" ]; then
    shift
    [ $# -gt 0 ] || { echo "keep_awake: no command after --" >&2; exit 2; }
    echo "Keeping the Mac awake while this runs: $*"
    exec caffeinate "$flags" "$@"
fi

case "${1:-}" in
    "")
        echo "Keeping the Mac awake until Ctrl+C"
        exec caffeinate "$flags" ;;
    *h) secs=$(( ${1%h} * 3600 )) ;;
    *m) secs=$(( ${1%m} * 60 )) ;;
    *s) secs=${1%s} ;;
    *)  secs=$1 ;;
esac
case "$secs" in
    ''|*[!0-9]*) echo "keep_awake: can't read duration '$1' (use e.g. 90m, 2h, 3600)" >&2; exit 2 ;;
esac
echo "Keeping the Mac awake for $1 (until $(date -v+"${secs}"S '+%H:%M'); Ctrl+C to stop)"
exec caffeinate "$flags" -t "$secs"
