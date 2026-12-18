#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
user=$(id -un)
root=${STORE:-/var/tmp/$user-weak-v0-20k}
image=weak-v0-20k-$user:seed0
prefix=weak-v0-20k-$user
folder="$root/out/experiments/seed_0/weak"
opts=(--user "$(id -u):$(id -g)" -e USER="$user" -e LOGNAME="$user"
      -v "$root/data:/data" -v "$root/cache:/cache" -v "$root/out:/out")
case ${1:-help} in
  prepare)
    export BUILDX_CONFIG=${BUILDX_CONFIG:-"$root/buildx"}
    mkdir -p "$root"/{cache,data,out,logs} "$BUILDX_CONFIG"
    docker build -t "$image" .
    docker run --rm "${opts[@]}" "$image" python train.py prepare --fid 50000 ;;
  start|resume)
    gpu=${2:?Specify one free GPU index}
    [[ "$gpu" =~ ^[0-9]+$ ]] || { echo "Expected a single GPU index"; exit 2; }
    [[ -d "$root/logs" ]] || { echo "Run prepare first"; exit 1; }
    args=()
    if [[ $1 == resume ]]; then
      [[ -f "$folder/latest.pt" ]] || { echo "Missing latest.pt"; exit 1; }
      args+=(--resume)
    elif [[ -e "$folder/settings.json" || -e "$folder/latest.pt" ]]; then
      echo "Run already exists. Use resume or a new STORE."; exit 1
    fi
    name="$prefix-$(date +%Y%m%d-%H%M%S)"
    docker run -d --name "$name" --gpus "device=$gpu" "${opts[@]}" "$image" \
      python -u ../weak_v0.py "${args[@]}"
    echo "$name" > "$root/logs/weak"
    echo "$name -> $folder" ;;
  smoke) docker run --rm "${opts[@]}" "$image" python ../weak_v0.py --smoke --out /tmp ;;
  logs) docker logs --tail 40 -f "$(cat "$root/logs/weak")" ;;
  status)
    docker ps -a --filter "name=$prefix" --format '{{.Names}}  {{.Status}}'
    if [[ -s "$folder/train.jsonl" ]]; then tail -1 "$folder/train.jsonl"; fi
    echo "$folder" ;;
  report) docker run --rm "${opts[@]}" "$image" python report.py /out/experiments/seed_0 ;;
  *) echo "bash run.sh prepare | smoke | start GPU | resume GPU | logs | status | report" ;;
esac
