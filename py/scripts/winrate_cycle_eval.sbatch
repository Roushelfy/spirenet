#!/usr/bin/env bash
set -euo pipefail
root=$1
project=$2
python=$3
stage=$4
registration=$5
registration_sha=$6
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export DOTNET_ROOT="$project/builds/dotnet9" SPIREHOST_GAME_DIR="$project/assets/game"
export PATH="$DOTNET_ROOT:$PATH"
export CUDA_CACHE_PATH="$root/cache/cuda" TMPDIR="$root/tmp"
printf '%s  %s\n' "$registration_sha" "$registration" | sha256sum -c --quiet
if [[ "$stage" == d0 ]]; then
    contract=$(jq -er --argjson i "$SLURM_ARRAY_TASK_ID" '.tasks[$i].contract' "$registration")
    trainer=$(jq -er --arg name "$contract" '.evaluators[$name].path' "$registration")
    trace="$root/source/winrate_cycle_trace.py"
    sha256sum -c --quiet "$root/source/d0-launch.SHA256SUMS"
    cd "$trainer/py"
    export PYTHONPATH="$PWD"
    exec "$python" -B "$trace" "$registration" "$registration_sha" "$SLURM_ARRAY_TASK_ID" \
        "$root/diagnostics/tasks/$SLURM_ARRAY_TASK_ID"
fi
trainer=$(jq -er '.evaluator.path' "$registration")
source_manifest=$(jq -er '.evaluator.source.path' "$registration")
jq -er '.evaluator.source | "\(.sha256)  \(.path)"' "$registration" | sha256sum -c --quiet
cd "$trainer/py"
export PYTHONPATH="$PWD"
"$python" -B -m scripts.winrate_fixed_pair_slurm check-runtime "$root/source" "$trainer"
exec "$python" -B -m scripts.winrate_shards --jobs "$registration" --jobs-sha256 "$registration_sha" \
    --index "$SLURM_ARRAY_TASK_ID" --engine "$PWD/scripts/eval_combat_macro.py" --source-manifest "$source_manifest"
