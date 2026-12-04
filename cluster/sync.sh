#!/bin/bash
# Copy MafiaLab between the laptop and the FINKI GPGPU cluster. Run on the laptop, from anywhere.
#
#   bash cluster/sync.sh push   committed code (git HEAD) -> ~/ABS/MafiaLab
#   bash cluster/sync.sh pull   the cluster's data/games and data/experiments -> data/cluster/,
#                               the job logs -> data/cluster/logs/
#
# The cluster plays and caches on its own: no laptop games or reply cache go up, and pull never
# touches the laptop's data/games, data/experiments or data/cache. Summaries of cluster games:
#   mafialab summary --players 6 --out-dir data/cluster/games
#   mafialab experiment summary chat --out-dir data/cluster/experiments
# Set CLUSTER to change the login (default martin.janev@10.10.65.6).
set -euo pipefail

HOST=${CLUSTER:-martin.janev@10.10.65.6}
REMOTE=ABS/MafiaLab
cd "$(dirname "$0")/.."

case ${1:-} in
  push)
    git diff --quiet HEAD || echo "Uncommitted changes are not sent, only the last commit."
    # code folders are replaced so files deleted on the laptop go away there too; .venv stays
    git archive --format=tar HEAD | ssh "$HOST" "mkdir -p $REMOTE && cd $REMOTE \
      && rm -rf src prompts configs tests cluster && tar -x && echo $(git rev-parse --short HEAD) > COMMIT"
    echo "Pushed $(git rev-parse --short HEAD) to $HOST:~/$REMOTE"
    ;;
  pull)
    mkdir -p data/cluster/logs
    # rsync copies only new or grown files, compressed; the three copies share one ssh login
    SSH="ssh -o ControlMaster=auto -o ControlPath=/tmp/mafialab-ssh-%C -o ControlPersist=60"
    for dir in games experiments; do
      rsync -az -e "$SSH" "$HOST:$REMOTE/data/$dir" data/cluster/
    done
    rsync -az -e "$SSH" "$HOST:ABS/results/" data/cluster/logs/
    echo "Pulled the cluster's games into data/cluster/ and its job logs into data/cluster/logs/"
    ;;
  *)
    echo "usage: bash cluster/sync.sh push | pull" >&2
    exit 2
    ;;
esac
