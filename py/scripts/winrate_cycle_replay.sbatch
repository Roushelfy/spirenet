#!/usr/bin/env bash
set -euo pipefail
root=$1
project=$2
python=$3
registration=$5
registration_sha=$6
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export DOTNET_ROOT="$project/builds/dotnet9" SPIREHOST_GAME_DIR="$project/assets/game" CUBLAS_WORKSPACE_CONFIG=:4096:8
export PATH="$DOTNET_ROOT:$PATH"
export CUDA_CACHE_PATH="$root/cache/cuda" TMPDIR="$root/tmp"
printf '%s  %s\n' "$registration_sha" "$registration" | sha256sum -c --quiet
trainer=$(jq -er .trainer.path "$registration")
previous=$(jq -er .previous "$registration")
jq -er '.source | "\(.sha256)  \(.path)"' "$registration" | sha256sum -c --quiet
sha256sum -c --quiet "$(jq -er .source.path "$registration")"
cd "$trainer/py"
export PYTHONPATH="$PWD"
env_root=$(jq -er .environment_root "$registration")
"$python" -B -m scripts.winrate_fixed_pair_slurm check-runtime "$env_root" "$trainer"
exec "$python" -B -m scripts.verify_winrate_cycle_round "$root" "$previous" "$root/replay/result"
