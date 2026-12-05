#!/usr/bin/env bash
set -euo pipefail
root=$1
project=$2
python=$3
stage=$4
registration=$5
registration_sha=$6
[[ "$stage" == r??-training ]]
folder=$(dirname "$registration")
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export DOTNET_ROOT="$project/builds/dotnet9" SPIREHOST_GAME_DIR="$project/assets/game"
export PATH="$DOTNET_ROOT:$PATH"
export CUDA_CACHE_PATH="$root/cache/cuda" TMPDIR="$root/tmp"
printf '%s  %s\n' "$registration_sha" "$registration" | sha256sum -c --quiet
manifest=$(jq -er '.source.path' "$registration")
jq -er '.source | "\(.sha256)  \(.path)"' "$registration" | sha256sum -c --quiet
sha256sum -c --quiet "$manifest"
trainer=$(jq -er '.trainer.path' "$registration")
cd "$trainer/py"
export PYTHONPATH="$PWD"
"$python" -B -m scripts.winrate_fixed_pair_slurm check-runtime "$folder" "$trainer"
task=$(jq -er --argjson i "$SLURM_ARRAY_TASK_ID" '.tasks[$i].id' "$registration")
run="$folder/train/$task"
mkdir -p "$run/ckpt"
exec 9>"$run/training.lock"
flock -n 9
config="$folder/configs/$task.json"
parent=$(jq -er '.parent.path' "$registration")
train_pid=
interrupt() {
    if [[ -n $train_pid ]]; then
        kill -INT "$train_pid" 2>/dev/null || true
        wait "$train_pid" || true
    fi
    exit 75
}
trap interrupt USR1
for milestone in d100k d250k d500k d1m; do
    if [[ -f "$run/ckpt/$milestone-continuation.json" ]]; then
        "$python" -B -m scripts.winrate_cycle_round freeze-stop "$folder" "$task" "$milestone"
        continue
    fi
    target=$(jq -er --arg name "$milestone" '.stops[$name]' "$registration")
    reached=0
    if [[ -s "$run/train_state.json" ]]; then
        reached=$(jq -er '.decisions' "$run/train_state.json")
    fi
    if (( reached > target )); then
        printf 'Missing exact %s receipt at %s decisions\n' "$milestone" "$reached" >&2
        exit 1
    fi
    resume=(--resume)
    if [[ ! -s "$run/ckpt/latest.pt" ]]; then
        if (( reached > 0 )); then
            printf 'Missing resumable checkpoint at %s decisions\n' "$reached" >&2
            exit 1
        fi
        resume+=(--resume-from "$parent")
    fi
    if (( reached < target )); then
        "$python" -B -m spire.train --config "$config" --max-env-decisions "$target" "${resume[@]}" &
        train_pid=$!
        wait "$train_pid"
        train_pid=
    fi
    "$python" -B -m scripts.winrate_cycle_round freeze-stop "$folder" "$task" "$milestone" --create
done
