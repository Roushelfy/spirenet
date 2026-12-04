#!/usr/bin/env bash
set -euo pipefail
root=$1
project=$2
python=$3
trainer=$4
inputs=$5
kind=$6
which=$7
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export DOTNET_ROOT="$project/builds/dotnet9" SPIREHOST_GAME_DIR="$project/assets/game"
export PATH="$DOTNET_ROOT:$PATH"
export CUDA_CACHE_PATH="$root/cache/cuda" TMPDIR="$root/tmp"
cd "$trainer/py"
export PYTHONPATH="$PWD"
printf '%s  %s\n' "$inputs" "$root/inputs.SHA256SUMS" | sha256sum -c --quiet
sha256sum -c --quiet "$root/inputs.SHA256SUMS"
"$python" -B -m scripts.winrate_fixed_pair_slurm check-runtime "$root" "$trainer"

case "$kind" in
    replay)
        fixture=$(jq -er --arg suite "$which" '.replay[$suite].path' "$root/protocol.json")
        export CUBLAS_WORKSPACE_CONFIG=:4096:8
        exec "$python" -B -m scripts.verify_continuation_replay "$which" "$root" \
            "$(dirname "$fixture")" "$root/diagnostics/$which"
        ;;
    train)
        run="$root/train/$which"
        mkdir -p "$run/ckpt"
        exec 9>"$run/training.lock"
        flock -n 9
        config="$root/configs/$which.json"
        parent=$(jq -er .parent.path "$root/branches/$which.json")
        train_pid=
        interrupt() {
            if [[ -n $train_pid ]]; then
                kill -INT "$train_pid" 2>/dev/null || true
                wait "$train_pid" || true
            fi
            exit 75
        }
        trap interrupt USR1
        for label in d100k d250k d500k d1m; do
            if [[ -f "$run/ckpt/$label-continuation.json" ]]; then
                "$python" -B -m scripts.winrate_continuation_wave freeze-stop "$root" "$which" "$label"
                continue
            fi
            target=$(jq -er --arg milestone "$label" '.milestones[$milestone]' "$root/protocol.json")
            reached=0
            if [[ -s "$run/train_state.json" ]]; then
                reached=$(jq -er .decisions "$run/train_state.json")
            fi
            if (( reached > target )); then
                printf 'Missing exact %s receipt at %s decisions\n' "$label" "$reached" >&2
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
            "$python" -B -m scripts.winrate_continuation_wave freeze-stop "$root" "$which" "$label" --create
        done
        ;;
    *)
        printf 'Unknown continuation action %s\n' "$kind" >&2
        exit 1
        ;;
esac
