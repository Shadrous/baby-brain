#!/bin/bash
# usage: tools/lane.sh "NAME|ARGS" "NAME|ARGS" ...   runs Kaggle train jobs one after another, pulling each output.
export PATH=$HOME/.local/bin:$PATH
cd "$(dirname "$0")/.."
for spec in "$@"; do
  name=${spec%%|*}; args=${spec#*|}
  until python3 tools/kaggle_run.py push $name -- "python -m bb2.train --out $name $args" 2>&1 | grep -q successfully; do sleep 120; done
  echo "started $name"
  sleep 120
  until python3 tools/kaggle_run.py status $name 2>&1 | grep -qE 'COMPLETE|ERROR|CANCEL'; do sleep 60; done
  python3 tools/kaggle_run.py pull $name >/dev/null 2>&1
  echo "$name: $(python3 tools/kaggle_run.py status $name 2>&1 | tail -1)"
done
