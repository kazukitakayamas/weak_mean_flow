#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")" && pwd)
work=${DRIFT_WORK_ROOT:-/var/tmp/$(id -un)-weakflow-drift}
prior=$work/experiment
job=weakflow-scratch10k-gpu1
out=$work/scratch10k_gpu1
rev=c4530dab4f723b91a520703021854da2b3f4b308

mkdir -p "$out"
exec 9>"$out/launch.lock"
flock -n 9 || { echo "Another launch is preparing this run"; exit 1; }
state=$(docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' "$job" 2>/dev/null || true)
case "$state" in
    running*) echo "Already running: $out"; exit 0 ;;
    "exited 0") echo "Completed: $out/comparison.csv"; exit 0 ;;
esac
gpu=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
busy=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n "${busy//[[:space:]]/}" ]]; then
    echo "GPU 1 has active compute PID(s): $busy" >&2
    exit 1
fi
if [[ -n "$state" ]]; then
    docker start "$job"
    exit 0
fi
image=$(docker inspect -f '{{.Image}}' weakflow-layer2-drift-7k-8k-gpu1)
for path in "$prior/$rev/configs/weak_logitnormal_w20.yaml" "$prior/inputs/data/cifar10_train_uint8.pt" "$prior/seed/step_007000.pt"; do
    [[ -r "$path" ]] || { echo "Required previous-run input missing: $path" >&2; exit 1; }
done
commit=$(git -C "$repo" rev-parse HEAD)
code="$work/scratch10k_code_$commit"
if [[ ! -d "$code" ]]; then
    stage=$(mktemp -d "$work/scratch10k-source.XXXXXXXX")
    git -C "$repo" archive HEAD run_resnet.py run_layer2_drift.py scratch10k.py scratch10k_report.py | tar -x -C "$stage"
    mv "$stage" "$code"
fi
mkdir -p "$out"/{hybrid,weak_only}
touch "$out"/{hybrid,weak_only}/worker.log
df -h "$out"
docker run -d --init --name "$job" --gpus "device=$gpu" \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e WEAKFLOW_REPO=/pinned \
    -e EXPERIMENT_COMMIT="$commit" -e OMP_NUM_THREADS=2 \
    -v "$prior/$rev:/pinned:ro" -v "$prior/inputs:/workspace/WeakMeanFlow:ro" \
    -v "$prior/seed:/seed:ro" -v "$code:/app:ro" -v "$out:/experiment" \
    --entrypoint python "$image" -Bu /app/scratch10k.py pair
echo "Results: $out"
echo "Workers: tail -F $out/{weak_only,hybrid}/worker.log"
