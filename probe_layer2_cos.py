"""Frozen Layer2 endpoint sensitivity probe."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, ResNet18_Weights
from weakflow.data import sample_data
from weakflow.model import MeanFlowNet, GroupNorm
from weakflow.time_sampling import bc

dev = torch.device("cuda")

def smoothify(module):

    for name, child in module.named_children():
        if isinstance(child, nn.ReLU):
            setattr(module, name, nn.SiLU())
        elif isinstance(child, nn.MaxPool2d):
            setattr(module, name, nn.AvgPool2d(child.kernel_size, child.stride, child.padding))
        else:
            smoothify(child)
    return module


def make_cnn(layer):

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    depth = ("layer1", "layer2", "layer3", "layer4").index(layer) + 1
    stages = [model.layer1, model.layer2, model.layer3, model.layer4]
    encoder = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool, *stages[:depth])
    encoder = smoothify(encoder).to(dev).eval().requires_grad_(False)
    mean = torch.tensor([.485, .456, .406], device=dev)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=dev)[None, :, None, None]

    def cnn(z):
        return encoder(((z + 1) / 2 - mean) / std)

    return cnn


def native_groupnorm(module):
    for name, child in module.named_children():
        if isinstance(child, GroupNorm):
            norm = nn.GroupNorm(child.num_groups, child.weight.numel(), eps=child.eps)
            norm.load_state_dict(child.state_dict())
            setattr(module, name, norm)
        else:
            native_groupnorm(child)
    return module


def select(z, pos):
    return z.flatten(2).index_select(2, pos)


def pixel_grid(pos):
    # align_corners=False の画素中心。選んだ位置だけを双線形補間する。
    xy = torch.stack((pos % 32, pos // 32), dim=-1)
    return ((xy.float() + .5) / 16 - 1).reshape(1, -1, 1, 2)


def timed(h, dh, he, t, r):
    g, length = (2 * t - 1)[:, None, None], (1 - r)[:, None, None]
    return (length * torch.cat([dh, 2 * h + g * dh], 1),
            length * torch.cat([h, g * h], 1), -torch.cat([he, he], 1))


def cnn_maps(z, y, e, cnn, stats):
    h, dh = torch.func.jvp(cnn, (z,), (y,))
    mean, std = stats
    return (h - mean) / std, dh / std, (cnn(e) - mean) / std


def generate(net, e, N=1):
    z = e
    for i in range(N, 0, -1):
        t = z.new_full((len(z),), i / N)
        r = z.new_full((len(z),), (i - 1) / N)
        z = z - bc(t - r) * net(z, r, t)
    return z


@torch.no_grad()
def probe_batch(net, cnn, stats, images, seed, samples, micro, alpha, omega):
    torch.manual_seed(seed)
    x = sample_data(images, samples, dev)
    x = torch.where(torch.rand(samples, 1, 1, 1, device=dev) < .5, x.flip(-1), x)
    e = torch.randn_like(x)
    t = torch.rand(samples, device=dev)
    pos = torch.randperm(1024, device=dev)[:64]
    grid = pixel_grid(pos)
    sums, squares = {}, {}
    for start in range(0, samples, micro):
        sl = slice(start, start + micro)
        noise, ts = e[sl], t[sl]
        y = noise - x[sl]
        z = x[sl] + bc(ts) * y
        r = torch.zeros_like(ts)
        fi = ts[:, None, None] * select(net(z, r, ts), pos)
        fu = select(net(noise, r, torch.ones_like(ts)), pos)
        target = select(y, pos)
        # Moving the generated image toward x8 changes the endpoint field by x1-x8.
        shift = select(noise - generate(net, noise, 8), pos) - fu
        h, dh, he = (F.grid_sample(v, grid.expand(len(ts), -1, -1, -1),
                                   padding_mode="border", align_corners=False).squeeze(-1)
                     for v in cnn_maps(z, y, noise, cnn, stats))
        banks = {"direct": (h, dh, he),
                 "cos": ((omega*h).cos(), -omega*(omega*h).sin()*dh, (omega*he).cos())}
        for name, features in banks.items():
            a, p, b = timed(*features, ts, r)
            base = a[:, :, None]*fi[:, None] + p[:, :, None]*target[:, None] + b[:, :, None]*fu[:, None]
            for label, k in (("before", base), ("after", base + alpha*b[:, :, None]*shift[:, None])):
                key = name, label
                k = k.double()
                sums[key] = sums.get(key, 0) + k.sum(0)
                squares[key] = squares.get(key, 0) + k.square().sum()
    return {key: ((total.square().sum()-squares[key]) /
                  (samples*(samples-1)*total.numel())).item() for key, total in sums.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--weight", choices=["raw", "ema"], default="ema")
    parser.add_argument("--batches", type=int, default=32)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--micro", type=int, default=16)
    parser.add_argument("--omega", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=.1)
    parser.add_argument("--seed", type=int, default=7319000)
    args = parser.parse_args()
    if min(args.samples, args.batches) < 2 or args.micro < 1 or not 0 < args.alpha <= 1 or args.omega <= 0:
        parser.error("invalid samples, batches, micro, alpha or omega")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state.get("layer", "layer2") != "layer2" or state["step"] != 7000:
        raise ValueError("Expected layer2 step 7000")
    stats = tuple(v.to(dev) for v in state["feature_stats"])
    if stats[0].shape[1] != 128:
        raise ValueError("Expected 128 Layer2 feature channels")
    net = native_groupnorm(MeanFlowNet(**state["net_cfg"])).eval().requires_grad_(False)
    net.load_state_dict(state["ema" if args.weight == "ema" else "model"])
    del state
    net.to(dev)
    cnn = make_cnn("layer2")
    images = torch.load("/workspace/WeakMeanFlow/data/cifar10_train_uint8.pt",
                        map_location="cpu", weights_only=True)
    args.out.mkdir(parents=True, exist_ok=True)
    print(torch.cuda.get_device_name(), args, flush=True)
    deltas = {"direct": [], "cos": []}
    with (args.out / "batches.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "bank", "U_before", "U_after", "delta"])
        for i in range(args.batches):
            scores = probe_batch(net, cnn, stats, images, args.seed+i, args.samples,
                                 args.micro, args.alpha, args.omega)
            for name in deltas:
                before, after = scores[name, "before"], scores[name, "after"]
                deltas[name].append(after-before)
                writer.writerow([args.seed+i, name, before, after, after-before])
            f.flush()
            print(f"batch {i+1}/{args.batches}", flush=True)
    with (args.out / "summary.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bank", "mean_delta", "se_delta", "negative_fraction"])
        for name, values in deltas.items():
            row = [name, mean(values), stdev(values)/math.sqrt(len(values)),
                   sum(v < 0 for v in values)/len(values)]
            writer.writerow(row)
            print(*row, flush=True)


if __name__ == "__main__":
    main()
