#!/usr/bin/env bash
set -euo pipefail
root=$1
project=$2
python=$3
trainer=$4
registration=$5
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export DOTNET_ROOT="$project/builds/dotnet9" SPIREHOST_GAME_DIR="$project/assets/game"
export PATH="$DOTNET_ROOT:$PATH"
export CUDA_CACHE_PATH="$root/cache/cuda" TMPDIR="$root/tmp"
cd "$trainer/py"
export PYTHONPATH="$PWD"
printf '%s  %s\n' "$registration" "$root/registration.SHA256SUMS" | sha256sum -c --quiet
sha256sum -c --quiet "$root/registration.SHA256SUMS"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits
if [ "$#" -gt 5 ]; then
    amendment=$6
    printf '%s  %s\n' "$7" "$amendment" | sha256sum -c --quiet
    checker=$(jq -r '.checker.path' "$amendment")
    jq -r '.checker | "\(.sha256)  \(.path)"' "$amendment" | sha256sum -c --quiet
    "$python" -B "$checker" check-runtime "$root" "$trainer"
else
    "$python" -B -m scripts.winrate_fixed_pair_slurm check-runtime "$root" "$trainer"
fi
grid_digest=$(sha256sum "$root/validation-jobs.json" | cut -d ' ' -f 1)
exec "$python" -B -m scripts.winrate_shards --jobs "$root/validation-jobs.json" \
    --jobs-sha256 "$grid_digest" --index "$SLURM_ARRAY_TASK_ID" --engine "$PWD/scripts/eval_combat_macro.py" \
    --source-manifest "$root/inputs.SHA256SUMS"
