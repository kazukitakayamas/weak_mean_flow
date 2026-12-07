#!/usr/bin/env bash
set -euo pipefail

# Run on the beignet1 host from the experiment checkout.
repo=$(cd "$(dirname "$0")" && pwd)
old=${SOURCE_CONTAINER:-weakflow-resnet-kazuki-20261206-002332}
job=weakflow-layer2-drift-7k-8k-gpu1
run=${SOURCE_RUN:-/workspace/WeakMeanFlow/weak_study/$old/resnet_depth_gpu_v1/47a22207692a/beignet1_qi9efwqd}
root=${DRIFT_ROOT:-$HOME/weak_mean_flow_storage/layer2_drift_gpu1}
mkdir -p "$root"
root=$(cd "$root" && pwd)
exec 9>"$root/launch.lock"
flock -n 9 || { echo "Another launch is preparing $root" >&2; exit 1; }

if docker container inspect "$job" >/dev/null 2>&1; then
    status=$(docker inspect -f '{{.State.Status}}' "$job")
    case "$status" in
        running) echo "$job is running. Use: docker logs -f $job"; exit 0 ;;
        exited)
            if [[ $(docker inspect -f '{{.State.ExitCode}}' "$job") == 0 ]]; then
                echo "$job already completed. Results: $root/results/comparison.csv"
                exit 0
            fi ;;
        created) ;;
        *) echo "$job is $status; inspect docker logs $job" >&2; exit 1 ;;
    esac
fi

gpu=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n "${pids//[[:space:]]/}" ]]; then
    echo "GPU 1 is in use (PID: $pids). No training was started." >&2
    exit 1
fi
if docker container inspect "$job" >/dev/null 2>&1; then
    docker start "$job"
    exit 0
fi

image=$(docker inspect -f '{{.Image}}' "$old")
mkdir -p "$root"/{seed,results,inputs/data,inputs/cache/torch/hub}
# Pull the immutable weakflow modules used for the original server experiment.
rev=c4530dab4f723b91a520703021854da2b3f4b308
if ! git -C "$repo" cat-file -e "$rev^{commit}" 2>/dev/null; then
    git -C "$repo" fetch --depth=1 origin "$rev"
fi
if [[ ! -d "$root/$rev" ]]; then
    stage=$(mktemp -d "$root/source.XXXXXXXX")
    git -C "$repo" archive "$rev" | tar -x -C "$stage"
    mv "$stage" "$root/$rev"
fi

copy_file() {
    local source_path=$1 target=$2
    [[ -s "$target" ]] && return 0
    docker cp "$old:$source_path" "$target.part"
    mv "$target.part" "$target"
}

# docker cp also works when the original training container is stopped.
copy_file "$run/settings.json" "$root/seed/settings.json"
copy_file "$run/layer2/step_007000.pt" "$root/seed/step_007000.pt"
copy_file /workspace/WeakMeanFlow/data/cifar10_train_uint8.pt "$root/inputs/data/cifar10_train_uint8.pt"
if [[ ! -d "$root/inputs/cache/torch/hub/checkpoints" ]]; then
    cache=$(mktemp -d "$root/inputs/cache/torch/hub/staging.XXXXXXXX")
    docker cp "$old:/workspace/WeakMeanFlow/cache/torch/hub/checkpoints/." "$cache/"
    mv "$cache" "$root/inputs/cache/torch/hub/checkpoints"
fi
# Keep the launch checkout immutable for restart even if the user moves it.
for file in run_resnet.py run_layer2_drift.py; do
    cp "$repo/$file" "$root/$file"
done
docker run -d --name "$job" --gpus "device=$gpu" \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e WEAKFLOW_REPO=/pinned \
    -v "$root/$rev:/pinned:ro" \
    -v "$root/run_resnet.py:/app/run_resnet.py:ro" \
    -v "$root/run_layer2_drift.py:/app/run_layer2_drift.py:ro" \
    -v "$root/inputs:/workspace/WeakMeanFlow" -v "$root/seed:/seed:ro" \
    -v "$root/results:/experiment" --entrypoint python "$image" -Bu /app/run_layer2_drift.py
echo "Logs: docker logs -f $job"
echo "Results: $root/results"
