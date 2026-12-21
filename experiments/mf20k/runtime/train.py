"""One arm per device. No external checkout, no DDP or automatic resume."""

import argparse
import fcntl
import hashlib
import json
import os
import time
from copy import deepcopy
from pathlib import Path

import torch
from torchvision.datasets import CIFAR10

from core import (
    CONFIG,
    TARGET,
    V0,
    SongUNet,
    calibrate,
    draw,
    lr,
    make_cnn,
    statistics_cnn,
    update_grad,
)
from measure import FID, effect, grid, probe, weak_probe
from models.ema import update_ema_net


def data(folder, download):
    # Raw torchvision order, separate fixed test examples for diagnostics.
    def get(train):
        a = CIFAR10(root=str(folder), train=train, download=download).data
        return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous()

    return get(True), get(False)


def atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_text(path, content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(content)
    os.replace(tmp, path)


def dump(path, s):
    save_text(path, json.dumps(s, indent=2, sort_keys=True, allow_nan=False))


def numeric(obj):
    return {k: (float(v) if isinstance(v, torch.Tensor) else v) for k, v in obj.items()}


def log(path, row):
    with path.open("a") as f:
        f.write(json.dumps(numeric(row), allow_nan=False) + "\n")


def trim(path, start):
    if path.exists():
        saved = []
        for line in path.read_text().splitlines():
            try:
                if json.loads(line)["step"] <= start:
                    saved.append(line + "\n")
            except json.JSONDecodeError:
                if len(saved) == 0:
                    raise
                break
        save_text(path, "".join(saved))


def train_arm(args, folder):
    tiny = args.smoke
    device = "cpu" if tiny else "cuda"
    if not tiny and not torch.cuda.is_available():
        raise RuntimeError("CUDA required for real training")
    seed = args.seed
    micro = args.micro if not tiny else 4
    n = 24 if tiny else 1024
    end = 2 if tiny else 20000
    sample_steps = 1 if tiny else 200
    checkpoint = 2 if tiny else 2000
    fid_n = 0 if tiny else args.fid
    arch = (
        dict(CONFIG, model_channels=8, channel_mult=[1, 2], attn_resolutions=[16], num_blocks=1)
        if tiny
        else CONFIG
    )
    arm = args.arm
    conf = dict(
        arm=arm,
        seed=seed,
        micro=micro,
        batch=n,
        steps=end,
        fid_n=fid_n,
        model=arch,
        adam=[0.9, 0.999],
        lr=0.0006,
        lr_initial=1e-8,
        warmup=10000,
        weight_decay=0,
        ema=0.99995,
        period=16,
        base_time=vars(V0),
        probe_every=sample_steps,
        checkpoint_every=checkpoint,
        torch=str(torch.__version__),
        smoke=tiny,
        time_rule="uniform_two_groups" if arm == "layer2" else "v0",
        targets=TARGET if arm != "mf" else None,
        weak_delay=0,
        weak_ramp=0,
        code=hashlib.sha256(
            b"".join(
                p.read_bytes()
                for p in sorted(Path(__file__).parent.rglob("*.py"))
                if p.name not in ("report.py", "verify.py", "sampling.py")
            )
        ).hexdigest(),
    )
    conf = json.loads(json.dumps(conf))
    cfgpath = folder / "settings.json"
    latest = folder / "latest.pt"
    if args.resume:
        if json.loads(cfgpath.read_text()) != conf or not latest.exists():
            raise ValueError("settings mismatch or missing latest.pt")
    elif cfgpath.exists():
        raise FileExistsError("Choose a new output directory or use --resume.")
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    if tiny:
        images, test = [torch.randint(256, (k, 3, 32, 32), dtype=torch.uint8) for k in (120, 10)]
    else:
        images, test = data(args.data, False)
    test = test[
        torch.randperm(len(test), generator=torch.Generator().manual_seed(seed + 18))[
            : (10 if tiny else 160)
        ]
    ]
    torch.manual_seed(seed)
    net = SongUNet(**arch).to(device).train()
    ema = deepcopy(net).requires_grad_(False).eval()
    ema.ema_decay = 0.99995
    opt = torch.optim.Adam(net.parameters(), lr=lr(1), betas=(0.9, 0.999), weight_decay=0.0)
    start = 0
    cnn = stats = weights = None
    torch.manual_seed(seed + 305)
    cnn = make_cnn(device, pretrained=not tiny)
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["settings"] != conf:
            raise ValueError("checkpoint mismatch")
        start = state["step"]
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        if arm != "mf":
            stats = tuple(v.to(device) for v in state["stats"])
            weights = state["weights"]
        del state
        for f in folder.glob("*.jsonl"):
            trim(f, start)
    print(
        "starting",
        arm,
        "from",
        start,
        "to",
        end,
        "params",
        sum(p.numel() for p in net.parameters()),
        flush=True,
    )
    ref = FID(images, device) if fid_n and start < end else None

    def caldraw(i, size, salt, *, proposal=False):
        key = seed * 1000003 + salt + i
        idx = torch.randint(
            len(images),
            (size,),
            generator=torch.Generator().manual_seed(key),
        )

        return draw(images, idx, key, device, arm, proposal=proposal,)

    if arm != "mf" and stats is None:
        stats = statistics_cnn(cnn, lambda i: caldraw(i, min(128, n), 731300), 1 if tiny else 32)
        weights = calibrate(
            net,
            cnn,
            stats,
            lambda i: caldraw(i, n, 883000, proposal=True),
            micro,
            arm == "layer2",
            1 if tiny else 3,
        )
        print("weights", weights, flush=True)

    def save(step):
        atomic(
            dict(
                settings=conf,
                step=step,
                model=net.state_dict(),
                ema=ema.state_dict(),
                opt=opt.state_dict(),
                stats=stats,
                weights=weights,
            ),
            latest,
        )

    pseed = seed + 882076
    probe_stats = (
        stats
        if arm == "weak"
        else statistics_cnn(
            cnn,
            lambda i: draw(
                images,
                torch.randint(
                    len(images),
                    (min(128, n),),
                    generator=torch.Generator().manual_seed(seed * 1000003 + 731300 + i),
                ),
                seed * 1000003 + 731300 + i,
                device,
                "weak",
            ),
            1 if tiny else 32,
        )
    )

    def check(model, measure_u=True):
        values = probe(model, test, pseed, min(micro, 32), device)
        if measure_u:
            values[0].update(
                weak_probe(model, test, pseed, min(micro, 32), device, cnn, probe_stats)
            )
        return values

    if not args.resume:
        dump(cfgpath, conf)
        dump(folder / "calibration.json", dict(weights=weights))
        first = check(net)
        for kind in ("raw", "ema"):
            log(folder / "probes.jsonl", dict(step=0, kind=kind, **first[0]))
        del first
        save(0)
    count = len(images) // n
    last_epoch = -1
    for step in range(start + 1, end + 1):
        detail = step in (1, 10, 50, 100) or step % sample_steps == 0
        milestone = step % checkpoint == 0
        if detail:
            before = check(net, False)
        if not tiny:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        epoch, j = divmod(step - 1, count)
        if epoch != last_epoch:
            order = torch.randperm(
                len(images), generator=torch.Generator().manual_seed(seed + epoch)
            )
            last_epoch = epoch
        key = seed * 1000000007 + step * 20000
        idx = order[n * j : n * (j + 1)]
        batch = draw(images, idx, key, device, arm, proposal=True,)
        opt.param_groups[0]["lr"] = lr(step)
        row = update_grad(net, batch, arm, cnn, stats, weights, micro, key + 100, detail)
        if not bool(torch.isfinite(row["grad"]) & torch.isfinite(row["objective"])):
            raise FloatingPointError(f"nonfinite at {step}")
        opt.step()
        update_ema_net(net, ema, step)
        opt.zero_grad(set_to_none=True)
        if not tiny:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        row.update(
            step=step,
            lr=lr(step),
            train_sec=elapsed,
            peak_GiB=0 if tiny else torch.cuda.max_memory_allocated() / 2**30,
        )
        log(folder / "train.jsonl", row)
        if detail:
            raw = check(net)
            log(folder / "updates.jsonl", dict(step=step, **effect(before, raw)))
            log(folder / "probes.jsonl", dict(step=step, kind="raw", **raw[0]))
            avg = check(ema)
            log(folder / "probes.jsonl", dict(step=step, kind="ema", **avg[0]))
            if milestone or step == 1:
                grid(folder / f"grid_{step:06}.png", raw, avg)
            print(
                arm,
                step,
                "diag/point/gap16",
                *(round(float(raw[0][k]), 6) for k in ("diag", "point", "gap16")),
                flush=True,
            )
            del raw, avg, before
        if not step % 25 or step == 1:
            print(
                arm,
                step,
                "lr",
                lr(step),
                "sec",
                round(elapsed, 3),
                "peak GiB",
                round(row["peak_GiB"], 2),
                flush=True,
            )
        if milestone:
            atomic(
                dict(
                    step=step,
                    model=net.state_dict(),
                    ema=ema.state_dict(),
                    settings=conf,
                    weights=weights,
                    stats=stats,
                ),
                folder / f"step_{step:06}.pt",
            )
            if ref:
                for kind, model in (("raw", net), ("ema", ema)):
                    score = ref(model, fid_n, seed + 557734)
                    log(folder / "fid.jsonl", dict(step=step, kind=kind, fid=score, n=fid_n))
                    print(arm, step, kind, "FID", score, flush=True)
        if milestone or step % 250 == 0:
            save(step)
        if milestone:
            try:
                from report import report

                report(folder.parent)
            except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
                print(
                    "Plot failed. Log files are intact. Re-run report.py:", repr(exc), flush=True
                )
    print("complete", arm, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["mf", "weak", "layer2", "prepare"])
    p.add_argument("--data", type=Path, default=Path("/data"))
    p.add_argument("--out", type=Path, default=Path("/out"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--micro", type=int, default=32)
    p.add_argument("--fid", type=int, choices=[0, 10000, 50000], default=50000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.micro < 1 or args.seed < 0:
        p.error("invalid micro or seed")
    if args.arm == "prepare":
        data(args.data, True)
        make_cnn("cpu")
        if args.fid:
            from torchmetrics.image.fid import FrechetInceptionDistance

            FrechetInceptionDistance(normalize=True, reset_real_features=False)
        print("CIFAR-10, ResNet18 and requested FID weights ready.")
    else:
        root = args.out / ("smoke" if args.smoke else "experiments") / f"seed_{args.seed}"
        folder = root / args.arm
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train_arm(args, folder)
