"""Frozen MF output interventions, with matched per-example budgets. No training."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from core import SongUNet, batches, u
from measure import FID, generate
from torchvision.datasets import CIFAR10
from torchvision.utils import save_image


def ms(x):
    return x.flatten(1).square().mean(1)


def bands(delta):
    # Same radial frequencies (cycles/pixel) as path.csv, including DC in low.
    h, w = delta.shape[-2:]
    radial = torch.hypot(torch.fft.fftfreq(h)[:, None], torch.fft.fftfreq(w)[None, :])
    masks = {"low": radial < .125, "mid": (.125 <= radial) & (radial < .25),
             "high": radial >= .25}
    spectrum = torch.fft.fft2(delta, norm="ortho")
    return {name: torch.fft.ifft2(spectrum * mask.to(delta.device), norm="ortho").real
            for name, mask in masks.items()}


def interventions(one, ref, budget):
    """Use unquantized outputs. Never amplify a component beyond its full size."""
    delta = ref - one
    parts = bands(delta)
    torch.testing.assert_close(sum(parts.values()), delta, atol=1e-5, rtol=1e-5)
    parts["full"] = delta
    lengths = {name: ms(v).sqrt() for name, v in parts.items()}
    common = torch.stack(list(lengths.values())).amin(0).clamp(max=budget)
    common = torch.where(common > 1e-7, common, 0.)
    yield "one", one
    yield "reference", ref
    for name, v in parts.items():
        change = v * (common / lengths[name].clamp_min(1e-7))[:, None, None, None]
        yield name + "_toward", one + change
        yield name + "_away", one - change


def load_model(path, kind, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state["settings"]
    if cfg["arm"] != "mf" or cfg["time_rule"] != "v0" or cfg["smoke"]:
        raise ValueError("Analysis 1 expects a real mf/v0 checkpoint")
    if path.name != f"step_{state['step']:06d}.pt":
        raise ValueError("Checkpoint step and filename disagree")
    model = SongUNet(**cfg["model"])
    model.load_state_dict(state["model" if kind == "raw" else "ema"], strict=True)
    return model.eval().requires_grad_(False).to(device), state["step"], cfg


def ode(net, z, steps):
    # Reverse Heun, two evaluations of the model's diagonal velocity per step.
    dt = 1. / steps
    for i in range(steps, 0, -1):
        t = z.new_full((len(z),), i / steps)
        r = z.new_full((len(z),), (i-1) / steps)
        v = u(net, z, t, t, None)
        z = z - .5*dt*(v + u(net, z - dt*v, r, r, None))
    return z


@torch.no_grad()
def outputs(net, n, seed, micro, reference, heun_steps, device):
    rng = torch.Generator().manual_seed(seed)
    first, target = [], []
    for sl in batches(n, 64):
        # Keep draws independent of the GPU microbatch as in the original audit.
        noise = torch.randn((sl.stop-sl.start, 3, 32, 32), generator=rng)
        for e in noise.split(micro):
            e = e.to(device)
            first.append(generate(net, e, 1).cpu())
            ref = generate(net, e, 16) if reference == "nfe16" else ode(net, e, heun_steps)
            target.append(ref.cpu())
        print("Generated", sl.stop, "/", n, flush=True)
    one, ref = torch.cat(first), torch.cat(target)
    if not (one.isfinite().all() and ref.isfinite().all()):
        raise ValueError("Non-finite generated output")
    return one, ref


@torch.no_grad()
def long_probe(net, test, micro, device):
    # Conditional point residual, self-field point residual and 2-step split at r=0,t=1.
    # Forward-mode AD is used only here, not in training.
    e = torch.randn(test.shape, generator=torch.Generator().manual_seed(882076))
    rows = []
    for sl in batches(len(test), micro):
        z = e[sl].to(device)
        y = z - (test[sl].to(device).float()/127.5 - 1)
        t = z.new_ones(len(z))
        r = torch.zeros_like(t)
        v = u(net, z, t, t, None)
        values = []
        for d in (y, v):
            pred, du = torch.func.jvp(
                lambda a, b: u(net, a, b, r, None), (z, t), (d, t))
            values.append(ms(pred + du - d))
        values.append(ms((z - pred) - generate(net, z, 2)))
        rows.append(torch.stack(values, dim=1).cpu())
    metrics = torch.cat(rows).mean(0).tolist()
    return dict(zip(("point_long_y", "point_long_v", "split_long"), metrics, strict=True))


@torch.no_grad()
def evaluate(metric, one, ref, budget, device, previews=None):
    # Reset only fake statistics. Use the same quantization convention as measure.FID.
    if metric.reset_real_features:
        raise ValueError("Expected persistent real stats")
    for name, out in interventions(one, ref, budget):
        if previews is not None:
            previews.append(out[:8].clone())
        metric.reset()
        for batch in out.split(64):
            pixels = ((batch.to(device)*.5+.5).clamp(0, 1)*255).floor()/255
            metric.update(pixels, real=False)
        score = metric.compute().item()
        if not math.isfinite(score):
            raise ValueError("Non-finite FID")
        if name == "one":
            base = score
        mean_gap = (metric.real_features_sum / metric.real_features_num_samples
                    - metric.fake_features_sum / metric.fake_features_num_samples)
        mean_term = mean_gap.square().sum().item()
        yield dict(route=name, fid=score, fid_gain=base-score,
                   fid_mean=mean_term, fid_cov=score-mean_term,
                   move_rms=ms(out-one).mean().sqrt().item(),
                   pixel_mse_to_ref=ms(out-ref).mean().item(),
                   clip_fraction=(out.abs()>1).float().mean().item())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", nargs="+", type=Path)
    p.add_argument("--data", type=Path, required=True, help="Existing torchvision CIFAR10 root")
    p.add_argument("--out", type=Path, required=True, help="New results directory")
    p.add_argument("--download", action="store_true", help="Download CIFAR10 if missing")
    p.add_argument("--memory-gib", type=float, help="Optional CUDA allocator limit")
    p.add_argument("--kind", choices=("raw", "ema"), default="raw")
    p.add_argument("--reference", choices=("nfe16", "ode"), default="nfe16")
    p.add_argument("--heun-steps", type=int, default=20)
    p.add_argument("--rms", type=float, default=.02)
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--seed", type=int, default=557734)
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if not (0 < args.rms < math.inf and args.n >= 2 and args.micro > 0 and args.heun_steps > 0):
        p.error("Invalid sample count, budget or batch/solver size")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA required for this run")
    if not all(c.is_file() for c in args.checkpoints):
        p.error("Missing checkpoint")
    if args.memory_gib is not None:
        if not args.device.startswith("cuda") or args.memory_gib <= 0:
            p.error("A positive --memory-gib requires CUDA")
        cap = args.memory_gib * (2**30) / torch.cuda.get_device_properties(args.device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., cap), args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    config = dict(vars(args), torch_version=str(torch.__version__))
    (args.out / "settings.json").write_text(json.dumps(config, default=str, indent=2))
    metric = None
    test = None
    training = None
    for ckpt in args.checkpoints:
        model, step, cfg = load_model(ckpt, args.kind, args.device)
        if training is not None and training != cfg:
            raise ValueError("Use checkpoints from the same experiment")
        training = cfg
        folder = args.out / f"step_{step:06d}"
        folder.mkdir()
        (folder / "source.json").write_text(json.dumps(cfg, indent=2))
        if test is None:
            test = torch.from_numpy(CIFAR10(str(args.data), train=False, download=args.download).data)
            test = test[torch.randperm(len(test), generator=torch.Generator().manual_seed(18))[:160]]
            test = test.permute(0, 3, 1, 2)
        print("Evaluating frozen", cfg["arm"], step, args.kind, "on", args.device, flush=True)
        stats = long_probe(model, test, args.micro, args.device)
        one, ref = outputs(model, args.n, args.seed, args.micro, args.reference,
                           args.heun_steps, args.device)
        del model
        if metric is None:
            real = torch.from_numpy(CIFAR10(str(args.data), train=True).data).permute(0, 3, 1, 2)
            metric = FID(real, args.device).metric
        metric.to(args.device)
        previews = []
        with (folder / "interventions.csv").open("x", newline="") as f:
            for i, row in enumerate(evaluate(metric, one, ref, args.rms, args.device, previews)):
                row.update(step=step, kind=args.kind, n=args.n, seed=args.seed,
                           reference=args.reference, **stats)
                if i == 0:
                    writer = csv.DictWriter(f, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(step, row["route"], "FID", row["fid"], "gain", row["fid_gain"], flush=True)
        save_image(torch.cat(previews)*.5+.5, folder / "routes.png", nrow=min(8, args.n))
        metric.cpu()
        (folder / "DONE").touch()


if __name__ == "__main__":
    main()
