"""Continue both Layer2 arms from the same 7k checkpoint on one GPU."""
from pathlib import Path
import json
import math
import os

import pandas as pd
import torch

import run_resnet as base


START = 7000
END = 8000
PEERS = 64
INITIAL_GRAD_RATIO = 0.10
TEMPERATURES = (0.02, 0.05, 0.2)
OUT = Path("/experiment")
INPUT = Path("/seed")


@torch.no_grad()
def drift_target(fake, real):
    # Each spatial location compares its B vectors with the same location in other images.
    b, c, h, w = fake.shape
    query = fake.flatten(2).permute(2, 0, 1).contiguous()
    positive = real.flatten(2).permute(2, 0, 1).contiguous()
    points = torch.cat((positive, query), dim=1)
    distance = torch.cdist(query, points)
    avg_distance = distance.mean().clamp_min(1e-6)
    scale = avg_distance / math.sqrt(c)
    distance = distance / avg_distance
    distance[:, :, b:].diagonal(dim1=1, dim2=2).fill_(float("inf"))
    field = torch.zeros_like(query)
    for temperature in TEMPERATURES:
        logits = -distance / temperature
        affinity = ((logits.log_softmax(-1) + logits.log_softmax(-2)) * 0.5).exp()
        pos, neg = affinity.split(b, dim=-1)
        pull = pos * neg.sum(dim=-1, keepdim=True)
        push = neg * pos.sum(dim=-1, keepdim=True)
        vector = (pull @ positive - push @ query) / scale
        field += vector / vector.square().mean().sqrt().clamp_min(1e-8)
    field = field.permute(1, 2, 0).reshape(b, c, h, w)
    return scale, fake / scale + field


def one_step(net, e):
    t = e.new_ones(len(e))
    return e - net(e, torch.zeros_like(t), t)


def grad_norm(grads):
    return torch.linalg.vector_norm(torch.stack([g.norm() for g in grads if g is not None])).item()


def drift_backward(net, cnn, step, micro, history, *, fixed_weight=None):
    # Independent RNG keeps the weak batch identical across the two arms.
    cpu_rng = torch.Generator().manual_seed(2800000 + step)
    idx = torch.randint(len(base.images), (PEERS,), generator=cpu_rng)
    real = base.images[idx].to(base.dev).float().div_(127.5).sub_(1)
    noise = torch.randn(real.shape, generator=cpu_rng).to(base.dev)
    chunks = noise.split(micro)
    with torch.no_grad():
        fake_features = torch.cat([cnn(one_step(net, e)) for e in chunks])
        real_features = torch.cat([cnn(x) for x in real.split(micro)])
        scale, target = drift_target(fake_features, real_features)

    params = list(net.parameters())
    old = [p.grad for p in params]
    net.zero_grad(set_to_none=True)
    value = noise.new_zeros(())
    for e, subtarget in zip(chunks, target.split(micro)):
        predicted = cnn(one_step(net, e)) / scale
        loss = (predicted - subtarget).square().sum() / target.numel()
        loss.backward()
        value += loss.detach()

    drift_norm = grad_norm([p.grad for p in params])
    weak_norm = grad_norm(old)
    if not (math.isfinite(weak_norm) and math.isfinite(drift_norm)) or (fixed_weight is None and step == START + 1 and min(weak_norm, drift_norm) <= 0):
        raise FloatingPointError(f"Invalid gradient at {step}: weak={weak_norm}, drift={drift_norm}")
    weight = fixed_weight
    if weight is None:
        weight = (INITIAL_GRAD_RATIO * weak_norm / drift_norm if step == START + 1
                  else history[-1]["drift_lambda"])
    for p, weak in zip(params, old):
        if p.grad is None:
            p.grad = weak
        elif weak is None:
            p.grad.mul_(weight)
        else:
            p.grad = weak.add_(p.grad, alpha=weight)
    ratio = weight * drift_norm / max(weak_norm, 1e-12)
    if step in (1, START + 1) or step % 100 == 0:
        print(f"drift step={step} peers={PEERS} lambda={weight:.5g} grad_ratio={ratio:.4g}", flush=True)
    return dict(drift_loss=value.item(), drift_lambda=weight, drift_grad_ratio=ratio)


@torch.no_grad()
def paired_metrics(net, noise, reference, cnn, sd):
    pixel, feature = [], []
    for e, ref in zip(noise.split(16), reference.split(16)):
        x = one_step(net, e.to(base.dev))
        ref = ref.to(base.dev)
        pixel.append((x-ref).square().flatten(1).mean(1).cpu())
        feature.append(((cnn(x)-cnn(ref))/sd).square().flatten(1).mean(1).cpu())
    return dict(pixel_mse=torch.cat(pixel).mean().item(), layer2_mse=torch.cat(feature).mean().item())


def main():
    source = INPUT / "step_007000.pt"
    old_settings = json.loads((INPUT / "settings.json").read_text())
    if old_settings != json.loads(json.dumps(base.settings)):
        raise ValueError("7k settings.json differs from the pinned training settings")
    base.images = torch.load(base.data_file, map_location="cpu", weights_only=True)
    state = torch.load(source, map_location="cpu", weights_only=True)
    if state["layer"] != "layer2" or state["step"] != START or state["net_cfg"] != base.cfg["model"]:
        raise ValueError("Expected the original 7000-step Layer2 checkpoint")
    noise = torch.randn(256, 3, 32, 32, generator=torch.Generator().manual_seed(431207))
    cnn = base.make_cnn("layer2")
    ref_net = base.native_groupnorm(base.MeanFlowNet(**state["net_cfg"])).to(base.dev).eval()
    ref_net.load_state_dict(state["ema"])
    reference = torch.cat([base.generate(ref_net, e.to(base.dev), 16).cpu() for e in noise.split(16)])
    sd = state["feature_stats"][1].to(base.dev)
    initial = paired_metrics(ref_net, noise, reference, cnn, sd)
    base.save_image((reference[:16]/2+.5).clamp(0, 1), OUT/"reference_7000_16nfe.png", nrow=4)
    del ref_net, state
    base.STEPS, base.EVAL_STEPS, base.NFES = END, (END,), (1, 16)
    base.MICRO, base.FORWARD_MICRO, base.MICRO_CANDIDATES = 16, 32, ()
    config = dict(start=START, end=END, order=["hybrid", "weak_only"], peers=PEERS,
                  temperatures=TEMPERATURES, initial_grad_ratio=INITIAL_GRAD_RATIO,
                  micro=base.MICRO, forward_micro=base.FORWARD_MICRO, base=old_settings)
    (OUT / "experiment.json").write_text(json.dumps(config, indent=2))
    print(f"GPU={torch.cuda.get_device_name()}  {START}->{END}  micro=16/32  peers={PEERS}", flush=True)
    for arm in config["order"]:
        base.OUT = OUT / arm
        folder = base.OUT / "layer2"
        folder.mkdir(parents=True, exist_ok=True)
        latest = folder / "latest.pt"
        if not latest.exists():
            # The seed is on a separate read-only mount. The trainer replaces this link atomically.
            latest.symlink_to(source)
        def evaluate_checkpoint(models, folder, step):
            ema = models["ema"]
            base.evaluate({"ema": ema}, folder, step)
            scores = paired_metrics(ema, noise, reference, cnn, sd)
            table = folder / "paired.csv"
            tmp = table.with_suffix(".tmp")
            pd.DataFrame([dict(step=START, **initial), dict(step=step, **scores)]).to_csv(tmp, index=False)
            os.replace(tmp, table)
        print(f"arm={arm} output={folder}", flush=True)
        base.train_layer("layer2", extra_backward=drift_backward if arm == "hybrid" else None,
                         evaluate_checkpoint=evaluate_checkpoint)

    rows = []
    for arm in config["order"]:
        folder = OUT / arm / "layer2"
        table = pd.read_csv(folder / "eval" / f"step_{END:06d}" / "fid.csv")
        paired = pd.read_csv(folder / "paired.csv")
        rows.append(table.merge(paired, on="step").assign(arm=arm))
    summary = pd.concat(rows, ignore_index=True)
    summary.to_csv(OUT / "comparison.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
