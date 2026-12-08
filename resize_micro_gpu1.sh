#!/usr/bin/env bash
set -euo pipefail

# The completed 7k pilot and the currently running scratch pair have distinct names.
original=weakflow-scratch10k-gpu1
old=$original
previous=weakflow-scratch10k-gpu1-m64
new=weakflow-scratch10k-gpu1-micro-ladder
repo=$(cd "$(dirname "$0")" && pwd)
out=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/experiment"}}{{.Source}}{{end}}{{end}}' "$old")
[[ -d "$out" ]] || { echo "Missing scratch experiment mount: $out" >&2; exit 1; }
exec 9>"$out/launch.lock"
flock -n 9 || { echo "Another launch is in progress" >&2; exit 1; }
new_state=$(docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' "$new" 2>/dev/null || true)
case "$new_state" in
    running*) echo "Already running: $new"; exit 0 ;;
    "exited 0") echo "Completed: $out/comparison.csv"; exit 0 ;;
esac
# Pick the active predecessor whether or not the previous resizing command was run.
previous_state=$(docker inspect -f '{{.State.Status}}' "$previous" 2>/dev/null || true)
original_state=$(docker inspect -f '{{.State.Status}}' "$original")
if [[ -n "$previous_state" && ( "$original_state" != running || "$previous_state" == running ) ]]; then
    old=$previous
fi
old_state=$(docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' "$old")
if [[ "$old_state" == "exited 0" && -s "$out/comparison.csv" && -z "$new_state" ]]; then
    echo "The original run already completed: $out/comparison.csv"
    exit 0
fi
config=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$old")
original_commit=$(sed -n 's/^EXPERIMENT_COMMIT=//p' <<<"$config")
expected=a916da53841dcaa15155fa45a61f910d0bbf7625
[[ "$original_commit" == "$expected" ]] || { echo "Unexpected original run revision: $original_commit" >&2; exit 1; }
gpu=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
busy=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
own=""
if [[ "$old_state" == running* ]]; then
    own=$(docker top "$old" -eo pid | awk 'NR>1 {print $1}')
fi
for pid in $busy; do
    if ! grep -Fxq "$pid" <<<"$own"; then
        echo "GPU1 also has an unrelated compute PID $pid. Original job left as is." >&2
        exit 1
    fi
done

if [[ -z "$new_state" ]]; then
    image=$(docker inspect -f '{{.Image}}' "$old")
    commit=$(git -C "$repo" rev-parse HEAD)
    work=$(dirname "$out")
    code="$work/scratch10k_resize_$commit"
    if [[ ! -d "$code" ]]; then
        stage=$(mktemp -d "$work/resize-source.XXXXXXXX")
        git -C "$repo" archive HEAD run_resnet.py run_layer2_drift.py scratch10k.py scratch10k_report.py | tar -x -C "$stage"
        mv "$stage" "$code"
    fi
    # Reuse every existing mount, including /experiment and the read-only inputs.
    # Import the new runner and run_resnet from /resize; /app remains the original code.
    docker create --init --name "$new" --gpus "device=$gpu" --volumes-from "$original" \
        --user "$(id -u):$(id -g)" -e HOME=/tmp -e WEAKFLOW_REPO=/pinned \
        -e EXPERIMENT_COMMIT="$original_commit" -e RESIZE_COMMIT="$commit" -e OMP_NUM_THREADS=2 \
        -v "$code:/resize:ro" --entrypoint python "$image" -Bu /resize/scratch10k.py resize
fi

if [[ "$old_state" == running* ]]; then
    docker stop -t 30 "$old"
fi
if ! docker start "$new"; then
    if [[ "$old_state" == running* ]]; then
        echo "Replacement failed to start; restarting original job" >&2
        docker start "$old"
    fi
    exit 1
fi
echo "Results: $out"
echo "Supervisor: docker logs -f $new"
echo "Workers: tail -n 8 -F $out/{weak_only,hybrid}/worker.log"
