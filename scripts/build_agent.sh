#!/bin/bash
# The agent's reasoning before generation, for a script set: world programs -> compiled programs -> effect plans + step
# plans. Needs the VLM server (scripts/serve_vlm.sh).
#   bash scripts/build_agent.sh my_scripts.json outputs/agent_mine
set -e
SCR=${1:?scripts json}; OUT=${2:?output folder}; mkdir -p "$OUT"
python -m agent.world_program gen "$SCR" "$OUT/programs.json"
python -m agent.plan_effects "$SCR" "$OUT/programs_compiled.json" "$OUT/plans_effects.json" &
python -m agent.plan_steps "$SCR" "$OUT/programs_compiled.json" "$OUT/plans_steps.json" &
wait
