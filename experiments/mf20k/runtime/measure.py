"""Read-only diagnostics. All probes use eval mode and untouched, fixed test inputs."""

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from core import batches, bc, u


def mse(x):
    return x.square().mean()


def cosine(a, b):
    return F.cosine_similarity(a.flatten(1), b.flatten(1)).mean()


def high(z):
    return z - F.avg_pool2d(z, 5, 1, 2, count_include_pad=False)


def generate(net, e, steps):
    z = e
    for j in range(steps, 0, -1):
        t = e.new_full((len(e),), j / steps)
        r = e.new_full((len(e),), (j - 1) / steps)
        z = z - bc(t - r) * u(net, z, t, r, None)
    return z


@torch.no_grad()
def probe(net, test, seed, micro, device):
    training = net.training
    net.eval()
    n = len(test)
    assert n % 5 == 0
    x = test.to(device).float() / 127.5 - 1
    e = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed)).to(device)
    t = (torch.arange(n, device=device) % 5 + 0.5) / 5
    r = t / 2
    y = e - x
    z = x + bc(t) * y
    outputs = []
    endpoint = []
    for sl in batches(n, micro):
        a, b, c, v = z[sl], t[sl], r[sl], y[sl]
        diag = u(net, a, b, b, None) - v
        pred, du = torch.func.jvp(
            lambda zz, tt, rr: u(net, zz, tt, rr, None),
            (a, b, c),
            (v, torch.ones_like(b), torch.zeros_like(c)),
        )
        point = pred + bc(b - c) * du - v
        mid = a - bc(b - c) * pred
        direct = a - bc(b) * u(net, a, b, torch.zeros_like(b), None)
        split = mid - bc(c) * u(net, mid, c, torch.zeros_like(c), None)
        
        # 1-NFEの実際の生成端点
        t1 = torch.ones_like(b)
        r0 = torch.zeros_like(b)

        # モデルの対角速度を用いた自己整合性診断
        v1 = u(net, e[sl], t1, t1, None)

        u1, du1 = torch.func.jvp(
            lambda zz, tt: u(
                net, zz, tt, r0, None
            ),
            (e[sl], t1),
            (v1, t1),
        )

        # h = 1
        endpoint.append(u1 + du1 - v1)
        outputs.append(
            (diag, point, direct - split, generate(net, e[sl], 1), generate(net, e[sl], 16))
        )
    diag, point, gap, one, multi = map(torch.cat, zip(*outputs, strict=True))
    net.train(training)
    result = {"point_01_diag": mse(torch.cat(endpoint)),}
    for name, value in (("diag", diag), ("point", point), ("split", gap)):
        result[name] = mse(value)
        for i in range(5):
            result[f"{name}_t{2 * i + 1}"] = mse(value[i::5])
    result.update(
        gap16=mse(one - multi),
        hf_cos=cosine(high(one), high(multi)),
        hf_ratio=mse(high(one)) / mse(high(multi)).clamp_min(1e-12),
        diversity=one.var(0, unbiased=False).mean()
        / x.var(0, unbiased=False).mean().clamp_min(1e-12),
        one_power=mse(one),
        clip_rate=(one.abs() > 1).float().mean(),
    )
    return result, one, multi


def effect(before, after):
    b, y, target = before
    a, out, _ = after
    # Fixed target removes the effect of a simultaneous change in the 16-step trajectory.
    result = {"d_" + k: a[k] - b[k] for k in ("diag", "point", "split", "gap16", "diversity")}
    for k in ("diag", "point", "split", "gap16", "diversity"):
        result["pre_" + k] = b[k]
        result["post_" + k] = a[k]
    result.update(
        to_old16=mse(out - target) - mse(y - target),
        displacement=mse(out - y).sqrt(),
        update_cos=cosine(out - y, target - y),
    )
    return result


def grid(path, raw, ema):
    # 8 seeds per row, rows ordered raw1, raw16, ema1, ema16.
    pics = torch.cat([v[:8] for v in (*raw[1:], *ema[1:])])
    save_image((pics * 0.5 + 0.5).clamp(0, 1), path, nrow=8, padding=1)


class FID:
    def __init__(self, train, device, bs=64):
        from torchmetrics.image.fid import FrechetInceptionDistance

        self.device, self.bs = device, bs
        m = FrechetInceptionDistance(normalize=True, reset_real_features=False).to(device)
        for x in train.split(bs):
            m.update(x.to(device).float() / 255, real=True)
        self.metric = m.cpu()

    @torch.no_grad()
    def __call__(self, net, n, seed):
        was = net.training
        net.eval()
        m = self.metric.to(self.device)
        m.reset()
        rng = torch.Generator().manual_seed(seed)
        for i in range(0, n, self.bs):
            e = torch.randn((min(n - i, self.bs), 3, 32, 32), generator=rng).to(self.device)
            x = (generate(net, e, 1) * 0.5 + 0.5).clamp(0, 1)
            m.update((x * 255).floor() / 255, real=False)
        v = m.compute().item()
        self.metric.cpu()
        net.train(was)
        return v



@torch.no_grad()
def weak_probe(net, test, seed, micro, device, cnn, stats):

    from core import (
        as_centered_g,
        coeffs,
        residual,
        select,
        time_matrix,
        kernel_u,
    )

    was = net.training
    net.eval()

    rng = torch.Generator().manual_seed(seed + 523)

    x = test.to(device).float() / 127.5 - 1

    e = torch.randn(
        x.shape, generator=rng
    ).to(device)

    # 評価分布は従来のqを維持
    pair = torch.sigmoid(
        2 * torch.randn(
            (len(x), 2), generator=rng
        ) - 2
    ).to(device)

    r = pair.min(1).values
    t = pair.max(1).values

    pos = torch.randperm(
        1024, generator=rng
    )[:64].to(device)

    z = (1 - bc(t)) * x + bc(t) * e

    sums, ss = {}, {}

    errors = []
    bank = {}

    for i in batches(len(x), micro):

        sub = (
            z[i],
            e[i] - x[i],
            t[i],
            r[i],
            e[i],
            None,
        )

        fi = (
            (t[i] - r[i])[:, None, None]
            * select(
                u(net, z[i], t[i], r[i], None),
                pos,
            )
        )

        yp = select(sub[1], pos)

        base = coeffs(
            sub,
            pos,
            cnn,
            stats,
            False,
            legacy_probe=True,
        )

        errors.append(
            (t[i] - r[i])[:, None, None] * yp - fi
        )

        for k, v in base.items():

            a, p, _ = v

            bank.setdefault(k, []).append(
                (
                    a.chunk(2, 1)[0],
                    p.chunk(2, 1)[0],
                )
            )

            # 旧F形式と旧G形式も維持
            for name, c in (
                (k, v),
                ("G_rt_" + k, as_centered_g(v, t[i], r[i])),
            ):
                q = residual(c, fi, yp, None).double()

                sums[name] = sums.get(name, 0) + q.sum(0)

                ss[name] = (
                    ss.get(name, 0) + q.square().sum()
                )

    net.train(was)

    n = len(x)

    result = {
        "heldout_U_" + k:
        (s.square().sum() - ss[k])
        / (n * (n - 1) * s.numel())

        for k, s in sums.items()
    }

    # 評価標本は元のqから抽出しているので
    # 重要度補正は適用しない
    M = time_matrix(t, r, use_is=False)

    R = torch.cat(errors)

    for k, pairs in bank.items():

        A, P = (
            torch.cat(v) for v in zip(*pairs)
        )

        result["heldout_U_K_" + k] = kernel_u(
            M, R, A, P
        )[0]

    return result
