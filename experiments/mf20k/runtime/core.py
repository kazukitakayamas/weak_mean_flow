"""Weak G(r,t) for arm=weak. The mf and uniform layer2 objectives are unchanged."""

import math
import statistics
from types import SimpleNamespace
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from models.augment import AugmentPipe
from models.time_sampler import sample_two_timesteps
from models.unet import SongUNet as SongUNet

V0 = SimpleNamespace(
    tr_sampler="v0",
    P_mean_t=-2.0,
    P_std_t=2.0,
    P_mean_r=-2.0,
    P_std_r=2.0,
    ratio=0.75,
    norm_eps=0.001,
    norm_p=0.75,
)
CONFIG = dict(
    img_resolution=32,
    in_channels=3,
    out_channels=3,
    channel_mult_noise=2,
    resample_filter=[1, 3, 3, 1],
    channel_mult=[2, 2, 2],
    encoder_type="standard",
    decoder_type="standard",
    dropout=0.2,
    augment_dim=6,
)
TARGET = {"H": 0.35, "L": 0.35, "LOW": 0.30}
AUG = AugmentPipe(p=0.12, xflip=1e8, yflip=0, scale=1, rotate_frac=0, aniso=1, translate_frac=1)


def lr(step):
    return 1e-8 + (0.0006 - 1e-8) * min((step - 1) / 10000.0, 1.0)


def bc(s):
    return s[:, None, None, None]


def batches(n, m):
    return [slice(i, min(n, i + m)) for i in range(0, n, m)]



MIX = 0.10
SHIFT = 4.0
ELL = 0.25
LAMBDA_K = 1.0


def proposal_times(t, r, idx):
    pick = idx[torch.rand(len(idx), device=t.device) < MIX]

    keep = torch.rand(len(pick), device=t.device) < 0.5

    # ソート済みの2時刻から一方をランダムに残す
    a = torch.where(keep, t[pick], r[pick])

    # もう一方をノイズ側の分布から引く
    b = torch.sigmoid(
        SHIFT + 2 * torch.randn_like(a, dtype=torch.float64)
    ).to(t)

    if not bool(((b > 0) & (b < 1) & (a != b)).all()):
        raise FloatingPointError("Invalid off-diagonal pair")

    t[pick], r[pick] = torch.maximum(a, b), torch.minimum(a, b)


def importance(t, r):
    delta = (SHIFT + 2) / 2

    def ratio(v):
        x = (torch.logit(v.double()) + 2) / 2
        return torch.exp(delta * x - 0.5 * delta**2)

    return 1 / (1 - MIX + MIX * (ratio(t) + ratio(r)) / 2)
    

def draw(images, idx, seed, device, arm, *, proposal=False):
    torch.manual_seed(seed)

    x = images[idx].to(device).float() / 255

    x = torch.where(
        bc(torch.rand(len(x), device=device) < 0.5),
        x.flip(-1),
        x,
    )

    x, labels = AUG(2 * x - 1)
    e = torch.randn_like(x)

    # 元のMeanFlowと共通の時刻抽出
    t, r = sample_two_timesteps(V0, len(x), device)

    pos = torch.randperm(1024, device=device)[:64]

    d = (r == t).nonzero().flatten()
    o = (r != t).nonzero().flatten()

    if not len(d) or len(o) < 4:
        raise RuntimeError("Insufficient diagonal/off-diagonal draws")

    groups = [o]

    # 新しい弱形式の学習・校正にのみ適用
    if arm == "weak" and proposal:
        proposal_times(t, r, o)

    # 過去の一様分布実験は維持
    if arm == "layer2":
        groups = list(o.chunk(2))

        r[groups[0]] = 0
        r[groups[1]] = 0.9 * torch.rand_like(r[groups[1]])

        t[o] = r[o] + (1 - r[o]) * torch.rand_like(t[o])

    z = (1 - bc(t)) * x + bc(t) * e

    def take(i):
        return tuple(a[i] for a in (z, e - x, t, r, e, labels))

    return take(d), [take(i) for i in groups], pos


def u(net, z, t, r, labels):
    return net(z, (t, t - r), labels)


def point(net, group, bs, micro, seed, diagonal):
    z, y, t, r, _, labels = group
    total = z.new_zeros(2)
    for i, sl in enumerate(batches(len(t), micro)):
        torch.manual_seed(seed + i)
        if diagonal:
            err = u(net, z[sl], t[sl], r[sl], labels[sl]) - y[sl]
        else:

            def func(a, b, c, sl=sl):
                return u(net, a, b, c, labels[sl])

            pred, du = torch.func.jvp(
                func,
                (z[sl], t[sl], r[sl]),
                (y[sl], torch.ones_like(t[sl]), torch.zeros_like(r[sl])),
            )
            err = pred - (y[sl] - bc(t[sl] - r[sl]) * du).detach()
        sq = err.flatten(1).square().sum(1)
        loss = (sq / (sq.detach() + V0.norm_eps) ** V0.norm_p).sum() / bs
        loss.backward()
        total += torch.stack([loss.detach(), sq.detach().sum() / (len(t) * 3072)])
    return total


# Layer2 feature definitions adapted from run_resnet.py @ 5f3c7964.
def smoothify(module):

    for name, child in module.named_children():
        if isinstance(child, nn.ReLU):
            setattr(module, name, nn.SiLU())
        elif isinstance(child, nn.MaxPool2d):
            setattr(module, name, nn.AvgPool2d(child.kernel_size, child.stride, child.padding))
        else:
            smoothify(child)
    return module


def make_cnn(dev, pretrained=True):
    layer = "layer2"

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    depth = ("layer1", "layer2", "layer3", "layer4").index(layer) + 1
    stages = [model.layer1, model.layer2, model.layer3, model.layer4]
    encoder = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool, *stages[:depth])
    encoder = smoothify(encoder).to(dev).eval().requires_grad_(False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=dev)[None, :, None, None]

    def cnn(z):
        return encoder(((z + 1) / 2 - mean) / std)

    return cnn


def select(z, pos):
    return z.flatten(2).index_select(2, pos)


def rgb_bands(z, pos):

    avg5 = F.avg_pool2d(z, 5, 1, 2, count_include_pad=False)
    avg13 = F.avg_pool2d(z, 13, 1, 6, count_include_pad=False)
    return select(z - avg5, pos), select(torch.cat([avg5 - avg13, avg13], 1), pos)


def pixel_grid(pos):
    # align_corners=False の画素中心。選んだ位置だけを双線形補間する。
    xy = torch.stack((pos % 32, pos // 32), dim=-1)
    return ((xy.float() + 0.5) / 16 - 1).reshape(1, -1, 1, 2)


@torch.no_grad()
def statistics_cnn(cnn, draw_fn, repeats=32):
    a = b = n = 0
    for i in range(repeats):
        _, groups, _ = draw_fn(i)
        for g in groups:
            h = cnn(g[0]).double()
            a = a + h.sum((0, 2, 3), keepdim=True)
            b = b + h.square().sum((0, 2, 3), keepdim=True)
            n += h.numel() // h.shape[1]
    mu = a / n
    std = (b / n - mu.square()).clamp_min(0).sqrt()
    return mu.float(), std.clamp_min(max(0.01 * std.median().item(), 1e-5)).float()


def score(t):
    # d/dt log q(r,t) on 0 < r < t < 1. Factor 2 and f(r) cancel.
    a = t.double()
    if not bool(((a > 0) & (a < 1)).all()):
        raise ValueError("Time on boundary in v0 off-diagonal batch")
    return ((2 * a - 1 - (torch.logit(a) + 2) / 4) / (a * (1 - a))).to(t.dtype)


class CenteredG(NamedTuple):
    # The first field is dk/dF for collect() and its manual U-statistic gradient.
    dk_dF: torch.Tensor
    interval: torch.Tensor
    upper: None = None


def as_centered_g(base, t, r):
    """Build G coefficients for sorted logit-normal times, with r held fixed.

    base[0] = (D_t + score(t)) applied to [psi, (2t-1)psi].
    D_t r = 0, so multiplying by (2r-1) needs no second CNN JVP.
    """
    a, _, upper = base
    if upper is not None:
        raise ValueError("Centered G here assumes the v0 time density.")
    b = (2 * r - 1)[:, None, None]
    # Basis order: 1, 2t-1, 2r-1, (2r-1)(2t-1).
    # k = A * (G - z_r), G = z_t - F, hence dk/dF = -A.
    return CenteredG(torch.cat([-a, -b * a], dim=1), (t - r)[:, None, None])


def coeffs(group, pos, cnn, stats, uniform, *, legacy_probe=False):
    z, y, t, r, e, _ = group
    grid = pixel_grid(pos)

    def at(v):
        return F.grid_sample(
            v,
            grid.expand(len(v), -1, -1, -1),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).squeeze(-1)

    mu, std = stats
    f, df = torch.func.jvp(cnn, (z,), (y,))
    feats = [at((f - mu) / std), at(df / std)]
    band = [rgb_bands(z, pos), rgb_bands(y, pos)]
    if uniform:
        feats.append(at((cnn(e) - mu) / std))
        band.append(rgb_bands(e, pos))
    high, low = zip(*band, strict=True)
    g = (2 * t - 1)[:, None, None]
    if not uniform:
        s = score(t)[:, None, None]

    def timed(h, dh, he=None):
        p = torch.cat([h, g * h], 1)
        a = torch.cat([dh, 2 * h + g * dh], 1)
        if uniform:
            length = (1 - r)[:, None, None]
            return length * a, length * p, -torch.cat([he, he], 1)
        base = (a + s * p, p, None)
        return base if legacy_probe else as_centered_g(base, t, r)

    return dict(H=timed(*high), L=timed(*feats), LOW=timed(*low))


def field(net, g, pos, upper, seed):
    z, _, t, r, e, labels = g
    if upper:
        z, t = e, torch.ones_like(t)
    torch.manual_seed(seed + int(upper))
    return (t - r)[:, None, None] * select(u(net, z, t, r, labels), pos)


def residual(c, fi, yp, fu):
    if isinstance(c, CenteredG):
        # G - z_r = (z_t - F) - (z_t - (t-r)y). Avoid subtracting close images.
        # z_r is constant along the interpolation at fixed r. The centered field
        # vanishes at t=r, and the logit-normal density vanishes at t=1.
        if fu is not None:
            raise ValueError("Unexpected upper endpoint in v0 G.")
        g_minus_zr = c.interval * yp - fi
        return -c.dk_dF[:, :, None] * g_minus_zr[:, None]
    # Original F for the common held-out v0 probe and uniform layer2 arm.
    a, p, b = c
    k = a[:, :, None] * fi[:, None] + p[:, :, None] * yp[:, None]
    return k if b is None else k + b[:, :, None] * fu[:, None]


def time_matrix(t, r, use_is):
    """
    時間カーネルと解析微分をまとめた行列。

    上段左  K
    上段右  dK/dt_j
    下段左  dK/dt_i
    下段右  d²K/dt_i dt_j
    """
    t, r = t.double(), r.double()

    a = 2 * t - 1
    b = 2 * r - 1

    # 既存の4時間基底のカーネル
    C = (1 + b[:, None] * b[None, :]) / 4

    d = t[:, None] - t[None, :]
    dr = r[:, None] - r[None, :]

    p = 1 / ELL**2

    # Gaussian RBF
    E = LAMBDA_K * torch.exp(
        -0.5 * p * (d**2 + dr**2)
    )

    # カーネル本体
    K = C * (1 + a[:, None] * a[None, :]) + E

    # dK/dt_i
    D = 2 * C * a[None, :] - p * d * E

    # d²K/dt_i dt_j
    H = 4 * C + (p - p**2 * d**2) * E

    # 重要度補正
    if use_is:
        w = importance(t, r)

        W = w[:, None] * w[None, :]

        K = K * W
        D = D * W
        H = H * W

    # U統計量なので同一標本同士の積を除外
    for block in (K, D, H):
        block.fill_diagonal_(0)

    return torch.cat(
        [
            torch.cat([K, D.T], 1),
            torch.cat([D, H], 1),
        ],
        0,
    )

def kernel_u(M, R, A, P):
    """
    M : [2N, 2N]
    R : [N, 3, pixels]
    A : [N, channels, pixels]
    P : [N, channels, pixels]

    R = G - z_r = (t-r)y - F
    A = D_t psi + score * psi
    P = psi

    戻り値は弱損失と dL/dF。
    """

    n = len(R)

    if n < 2:
        raise ValueError("U statistic requires at least 2 samples")

    B = torch.cat([A, P], 0).double()

    # [2N, channels, 3, pixels]
    X = (
        B[:, :, None, :]
        * R.double().repeat(2, 1, 1)[:, None]
    )

    den = n * (n - 1) * X[0].numel()

    # カーネル行列による全標本間の集計
    Y = (M @ X.flatten(1)).view_as(X)

    value = (X * Y).sum() / den

    # 手計算による勾配
    g0, g1 = (
        Y * B[:, :, None, :]
    ).sum(1).chunk(2, 0)

    # R = h*y - F なので負号が必要
    grad_F = -2 * (g0 + g1) / den

    return value, grad_F.to(R)



@torch.no_grad()
def collect_train(
    net,
    g,
    pos,
    cnn,
    stats,
    micro,
    uniform,
    seed,
):
    # 旧layer2実験は既存の処理を利用
    if uniform:
        return collect(
            net, g, pos, cnn, stats,
            micro, True, seed
        )

    t, r = g[2:4]

    M = time_matrix(t, r, use_is=True)

    parts = []
    errors = []
    bank = {k: [] for k in TARGET}

    for j, sl in enumerate(batches(len(t), micro)):
        sub = tuple(v[sl] for v in g)

        key = seed + 2 * j

        # F = (t-r)u
        fi = field(net, sub, pos, False, key)

        # G - z_r
        yp = select(sub[1], pos)

        interval = (t[sl] - r[sl])[:, None, None]

        errors.append(interval * yp - fi)

        # 既存のResNet18、RGB特徴、CNN JVPを利用
        base = coeffs(
            sub,
            pos,
            cnn,
            stats,
            False,
            legacy_probe=True,
        )

        for k, (a, p, _) in base.items():

            # 既存の [psi, (2t-1)psi] のうち
            # 時間基底を掛ける前の部分だけを取り出す
            A = a.chunk(2, 1)[0]
            P = p.chunk(2, 1)[0]

            bank[k].append((A, P))

        # 既存のbackward()と互換性を維持
        parts.append((sub, key, {}, fi, None))

    R = torch.cat(errors)

    values = {}

    for k, pairs in bank.items():
        A, P = (torch.cat(v) for v in zip(*pairs))

        values[k], grad = kernel_u(M, R, A, P)

        for part, chunk in zip(
            parts,
            grad.split(micro),
            strict=True,
        ):
            part[2][k] = [chunk]

    return parts, values
    

@torch.no_grad()
def collect(net, g, pos, cnn, stats, micro, uniform, seed):
    # Pooled moments across ALL off-diagonal examples, independent of microbatch.
    n = len(g[0])
    if n < 2:
        raise ValueError("U statistic requires at least 2 samples")
    sums, ss, blocks = {}, {}, []
    for j, sl in enumerate(batches(n, micro)):
        sub = tuple(v[sl] for v in g)
        key = seed + 2 * j
        fi = field(net, sub, pos, False, key)
        fu = field(net, sub, pos, True, key) if uniform else None
        yp = select(sub[1], pos)
        c = coeffs(sub, pos, cnn, stats, uniform)
        for name, triple in c.items():
            k = residual(triple, fi, yp, fu).double()
            sums[name] = sums.get(name, 0) + k.sum(0)
            ss[name] = ss.get(name, 0) + k.square().sum()
        blocks.append((sub, key, c, fi, yp, fu))
    values = {
        name: (s.square().sum() - ss[name]) / (n * (n - 1) * s.numel()) for name, s in sums.items()
    }
    parts = []
    for sub, key, c, fi, yp, fu in blocks:
        grads = {}
        for name, (dk_dF, _aux, b) in c.items():
            k = residual(c[name], fi, yp, fu).double()
            s = sums[name]
            delta = 2 * (s - k) / (n * (n - 1) * s.numel())
            grads[name] = [
                (delta * f[:, :, None]).sum(1).float() for f in ([dk_dF, b] if uniform else [dk_dF])
            ]
        parts.append((sub, key, grads, fi, fu))
    return parts, values


def backward(net, pack, pos, weights, check=False):
    for sub, key, grads, fi, fu in pack[0]:
        for j, previous in enumerate([fi] if fu is None else [fi, fu]):
            # Exact replay of the same dropout masks and microbatch geometry.
            out = field(net, sub, pos, bool(j), key)
            if check:
                torch.testing.assert_close(out.detach(), previous, rtol=2e-4, atol=2e-5)
            out.backward(sum(w * grads[k][j] for k, w in weights.items()))


def norm(net):
    return torch.linalg.vector_norm(
        torch.stack([p.grad.norm() for p in net.parameters() if p.grad is not None])
    )


def calibrate(net, cnn, stats, draw_fn, micro, uniform, repeats=3):
    ratios = {k: [] for k in TARGET}

    
    for i in range(repeats):
        d, groups, pos = draw_fn(i)
        bs = len(d[0]) + sum(len(g[0]) for g in groups)
        net.zero_grad(set_to_none=True)
        point(net, d, bs, micro, 750000 + i * 10000, True)
        dn = norm(net).item()
        packs = [
            collect_train(net, g, pos, cnn, stats, micro, uniform, 900000 + 10000 * i + 3000 * j)
            for j, g in enumerate(groups)
        ]

        
        for name in TARGET:
            net.zero_grad(set_to_none=True)
            for g, pack in zip(groups, packs, strict=True):
                backward(net, pack, pos, {name: len(g[0]) / bs}, check=i == 0 and name == "H")

            
            ratios[name].append(norm(net).item() / dn)
        del packs, pack
    net.zero_grad(set_to_none=True)
    weights = {k: v / statistics.median(ratios[k]) for k, v in TARGET.items()}
    if not all(math.isfinite(w) and w > 0 for w in weights.values()):
        raise ValueError(weights)
    return weights


def update_grad(net, batch, arm, cnn, stats, weights, micro, seed, detail=False):
    d, groups, pos = batch
    n = sum(len(g[0]) for g in groups)
    bs = n + len(d[0])
    net.zero_grad(set_to_none=True)
    ld, md = point(net, d, bs, micro, seed, True)
    metrics = dict(diag_mse=md, n_diag=len(d[0]), diag_objective=ld)

    
    if detail:
        saved = [p.grad.detach().clone() for p in net.parameters() if p.grad is not None]
        metrics["diag_grad"] = norm(net)

    
    off = 0
    
    for i, g in enumerate(groups):
        key = seed + 5000 * (i + 1)
        if arm == "mf":
            off, mse = point(net, g, bs, micro, key, False)
            metrics["off_mse"] = mse
            
        else:
            pack = collect_train(net, g, pos, cnn, stats, micro, arm == "layer2", key)
            w = {k: v * len(g[0]) / bs for k, v in weights.items()}
            backward(net, pack, pos, w)
            off = off + sum(w[k] * v for k, v in pack[1].items())
            metrics.update({f"U_{k}_{i}": v for k, v in pack[1].items()})
            del pack
            
    metrics.update(objective=ld + off, off_objective=off, grad=norm(net))
    if detail:
        vv = []
        for p, a in zip((p for p in net.parameters() if p.grad is not None), saved, strict=True):
            b = p.grad - a
            vv.append(torch.stack([(a * b).sum(), b.square().sum()]))
        dot, b2 = torch.stack(vv).sum(0)
        metrics["off_grad"] = b2.sqrt()
        metrics["grad_cos"] = dot / (metrics["diag_grad"] * b2.sqrt()).clamp_min(1e-24)
        h = torch.cat([g[2] - g[3] for g in groups])
        metrics.update(h_mean=h.mean(), long_fraction=(h >= 0.9).float().mean())
    return metrics
