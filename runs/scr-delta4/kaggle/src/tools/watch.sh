#!/bin/bash
# usage: tools/watch.sh JOB [JOB...]  - waits until all Kaggle jobs finish, pulls outputs; prints status lines.
export PATH=$HOME/.local/bin:$PATH
cd "$(dirname "$0")/.."
for j in "$@"; do
  until s=$(python3 tools/kaggle_run.py status $j 2>&1); echo "$s" | grep -qE 'COMPLETE|ERROR|CANCEL'; do sleep 60; done
  echo "$j: $s"
  python3 tools/kaggle_run.py pull $j >/dev/null 2>&1
done
