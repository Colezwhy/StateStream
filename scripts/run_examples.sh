#!/bin/bash
# All examples, each with the seed of its video on the project page (examples/seeds.json). Needs the agent server, as
# generate.py does. Several copies (one per GPU) can share the output folder.
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_examples.sh outputs/examples
set -e
OUT=${1:-outputs/examples}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
for SEED in $(python -c "import json; print(*sorted(set(json.load(open('$ROOT/examples/seeds.json')).values())))"); do
  IDS=$(python -c "import json; print(*[k for k, v in json.load(open('$ROOT/examples/seeds.json')).items() if v == $SEED])")
  python "$ROOT/generate.py" --out "$OUT" --ids $IDS --seeds $SEED
done
