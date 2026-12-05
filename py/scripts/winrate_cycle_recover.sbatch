#!/usr/bin/env bash
set -euo pipefail
root=$1
project=$2
python=$3
registration=$5
registration_sha=$6
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export DOTNET_ROOT="$project/builds/dotnet9" SPIREHOST_GAME_DIR="$project/assets/game"
export PATH="$DOTNET_ROOT:$PATH"
export CUDA_CACHE_PATH="$root/cache/cuda" TMPDIR="$root/tmp"
printf '%s  %s\n' "$registration_sha" "$registration" | sha256sum -c --quiet
[[ $(jq -er .index "$registration") == "$SLURM_ARRAY_TASK_ID" ]]
trainer=$(jq -er .evaluator.path "$registration")
analysis=$(jq -er .analysis.path "$registration")
jq -er '.analysis | "\(.sha256)  \(.path)"' "$registration" | sha256sum -c --quiet
cd "$trainer/py"
export PYTHONPATH="$PWD"
"$python" -B -m scripts.winrate_fixed_pair_slurm check-runtime "$root/source" "$trainer"
exec "$python" -B "$analysis" worker "$registration"
