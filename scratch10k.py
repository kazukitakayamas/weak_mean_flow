"""Two independently initialized Layer2 workers. Run via launch_scratch10k_gpu1.sh."""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from scratch10k_report import ARMS, refresh_report

OUT = Path("/experiment")
MILESTONES = (1000, 2000, 4000, 6000, 7000, 8000, 10000)
DRIFT_WEIGHT = 0.012972
LIMIT = 10 * 1024**3
CUDA_OOM = 86
MICRO_PAIRS = ((64, 128), (64, 64), (32, 64), (32, 32), (16, 32))


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def setup_gpu():
    import torch
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(LIMIT / total, 0)
    print(f"GPU={torch.cuda.get_device_name(0)}  allocator cap={LIMIT/1024**3:.0f} GiB", flush=True)


def prepare_reference():
    # Separate process: no model, optimizer or RNG state can be inherited by either trainer.
    setup_gpu()
    import torch
    import run_resnet as base
    path = OUT / "reference_7k.pt"
    if path.exists():
        return
    state = torch.load("/seed/step_007000.pt", map_location="cpu", weights_only=True)
    if (state["layer"], state["step"]) != ("layer2", 7000):
        raise ValueError("The evaluation reference must be the previous Layer2 7k EMA")
    net = base.native_groupnorm(base.MeanFlowNet(**state["net_cfg"])).to(base.dev).eval()
    net.load_state_dict(state["ema"])
    sd = state["feature_stats"][1].cpu()
    del state
    e = torch.randn(256, 3, 32, 32, generator=torch.Generator().manual_seed(431207))
    images = torch.cat([base.generate(net, x.to(base.dev), 16).cpu() for x in e.split(16)])
    base.save_image((images[:16]/2+.5).clamp(0, 1), OUT / "reference_7k_16nfe.png", nrow=4)
    base.save_checkpoint(dict(noise=e, images=images, sd=sd), path)


def train(arm):
    setup_gpu()
    import torch
    import pandas as pd
    import run_resnet as base
    import run_layer2_drift as drift
    base.images = torch.load(base.data_file, map_location="cpu", weights_only=True)
    base.OUT = OUT / arm
    base.STEPS, base.EVAL_STEPS = MILESTONES[-1], MILESTONES
    back = int(os.environ.get("SCRATCH10K_BACK_MICRO", "16"))
    forward = int(os.environ.get("SCRATCH10K_FORWARD_MICRO", str(2 * back)))
    base.MICRO, base.FORWARD_MICRO, base.MICRO_CANDIDATES = back, forward, ()
    ref = torch.load(OUT / "reference_7k.pt", map_location="cpu", weights_only=True)
    sd = ref["sd"].to(base.dev)
    cnn = base.make_cnn("layer2")

    def calibrate_weights(*args):
        path = OUT / "weak_weights.json"
        if arm == "weak_only" and not path.exists():
            write_json(path, base.calibrate(*args))
        if not path.exists():
            print("Waiting for weak_only step 501 to publish the common weak weights", flush=True)
        while not path.exists():
            time.sleep(2)
        return json.loads(path.read_text())

    def evaluate(models, folder, step):
        base.NFES = (1, 2, 4, 8, 16) if step == base.STEPS else (1, 16)
        ema = models["ema"]
        base.evaluate({"ema": ema}, folder, step)
        dest = folder / "eval" / f"step_{step:06d}"
        path = dest / "paired.csv"
        if not path.exists():
            scores = drift.paired_metrics(ema, ref["noise"], ref["images"], cnn, sd)
            tmp = path.with_suffix(".tmp")
            pd.DataFrame([dict(step=step, **scores)]).to_csv(tmp, index=False)
            tmp.replace(path)
        refresh_report(OUT)

    print(f"{arm}: scratch seed={base.SEED}, end={base.STEPS}, micro={back}/{forward}", flush=True)
    extra = partial(drift.drift_backward, fixed_weight=DRIFT_WEIGHT) if arm == "hybrid" else None
    base.train_layer("layer2", extra_backward=extra, evaluate_checkpoint=evaluate,
                     calibrate_weights=calibrate_weights)


def run_pair():
    # The supervisor itself does not import torch or create a CUDA context.
    import signal
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    script = [sys.executable, "-Bu", str(Path(__file__).resolve())]
    subprocess.run([*script, "reference"], check=True)
    config = dict(seed=42, steps=MILESTONES[-1], milestones=MILESTONES, gpu_index_on_host=1,
                  cap_gib_per_worker=10, batch=1024, micro=[16,32], peers=64,
                  drift_weight=DRIFT_WEIGHT, drift_start_step=1, weak_warmup=500,
                  fid_samples=10000, eval_weights="EMA", paired_reference="prior Layer2 7k EMA",
                  source_commit=os.environ["EXPERIMENT_COMMIT"])
    config_path = OUT / "experiment.json"
    if config_path.exists() and json.loads(config_path.read_text()) != json.loads(json.dumps(config)):
        raise RuntimeError("Existing run configuration differs: " + str(config_path))
    write_json(config_path, config)
    workers = {}
    try:
        for arm in ARMS:
            folder = OUT / arm
            folder.mkdir(exist_ok=True)
            with (folder / "worker.log").open("a") as log:
                workers[arm] = subprocess.Popen([*script, arm], stdout=log, stderr=subprocess.STDOUT)
            print(f"Started {arm}, pid={workers[arm].pid}. Log: {arm}/worker.log", flush=True)
        while workers:
            for arm, process in list(workers.items()):
                code = process.poll()
                if code is not None:
                    if code == CUDA_OOM:
                        print(f"{arm}: CUDA OOM; stopping the paired workers", flush=True)
                        raise SystemExit(CUDA_OOM)
                    if code:
                        raise RuntimeError(f"{arm} exited {code}. See {arm}/worker.log")
                    del workers[arm]
                    print(f"{arm} completed", flush=True)
            if workers:
                time.sleep(3)
    finally:
        for process in workers.values():
            if process.poll() is None:
                process.terminate()
        for process in workers.values():
            process.wait()
    refresh_report(OUT)


def resized_pair():
    # The original experiment.json describes the initial conditions. Record each
    # execution configuration separately so the initial run can still be resumed.
    current = OUT / "micro_current.json"
    first = MICRO_PAIRS[0]
    if current.exists():
        saved = json.loads(current.read_text())
        first = (saved["backward_micro"], saved["forward_micro"])
        # The previous 2-choice policy only wrote 16/32 after an OOM at 64/128.
        if "candidates" not in saved and first == (16, 32):
            first = (64, 64)
    for back, forward in MICRO_PAIRS[MICRO_PAIRS.index(first):]:
        record = dict(utc=datetime.now(timezone.utc).isoformat(), effective_batch=1024,
                      peers=64, backward_micro=back, forward_micro=forward, candidates=MICRO_PAIRS,
                      allocator_gib=10, commit=os.environ["RESIZE_COMMIT"])
        write_json(current, record)
        with (OUT / "micro_changes.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        print(f"Resume both workers at micro {back}/{forward} (effective batch 1024)", flush=True)
        proc = subprocess.run([sys.executable, "-Bu", str(Path(__file__).resolve()), "pair"],
                              env=dict(os.environ, SCRATCH10K_BACK_MICRO=str(back),
                                       SCRATCH10K_FORWARD_MICRO=str(forward)))
        if proc.returncode != CUDA_OOM or (back, forward) == MICRO_PAIRS[-1]:
            raise SystemExit(proc.returncode)
        print(f"CUDA OOM at {back}/{forward}; trying the next pair for both arms.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("pair", "resize", "reference", *ARMS))
    role = parser.parse_args().role
    if role == "pair":
        run_pair()
    elif role == "resize":
        resized_pair()
    elif role == "reference":
        prepare_reference()
    else:
        import torch
        try:
            train(role)
        except torch.cuda.OutOfMemoryError as exc:
            print(f"{role}: CUDA OOM: {exc}", flush=True)
            raise SystemExit(CUDA_OOM) from exc
