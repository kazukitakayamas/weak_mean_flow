"""Numerical tests with an actual small SongUNet, dropout, labeled augmentation and no downloads."""

from unittest.mock import patch

import torch

from core import (
    CONFIG,
    TARGET,
    V0,
    SongUNet,
    backward,
    batches,
    coeffs,
    collect,
    draw,
    field,
    lr,
    make_cnn,
    point,
    residual,
    score,
    select,
)
from models.meanflow import MeanFlow


def test(device):
    torch.manual_seed(77)
    images = torch.randint(256, (48, 3, 32, 32), dtype=torch.uint8)
    conf = dict(CONFIG, model_channels=8, channel_mult=[1, 2], num_blocks=1, attn_resolutions=[16])
    net = SongUNet(**conf).train().to(device)
    cnn = make_cnn(device, False)
    stats = (torch.zeros(1, 128, 1, 1, device=device), torch.ones(1, 128, 1, 1, device=device))

    def vector():
        return torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None])

    batches_by_arm = {
        arm: draw(images, torch.arange(24), 567, device, arm) for arm in ["mf", "weak", "layer2"]
    }
    for a, b in zip(batches_by_arm["mf"][1][0], batches_by_arm["weak"][1][0], strict=True):
        assert torch.equal(a, b)
    d, groups, pos = batches_by_arm["mf"]
    assert len(d[0]) > 0 and d[-1].shape[1] == 6

    # The official v0 loss on exactly the same per-group samples and RNG state.
    class Ref:
        args = V0

    ref = Ref()
    ref.net = net
    for g, is_diag in [(d, True), (groups[0], False)]:
        _, y, t, r, e, lab = g
        net.zero_grad(set_to_none=True)
        point(net, g, len(t), len(t), 777, is_diag)
        actual = vector()
        net.zero_grad(set_to_none=True)
        torch.manual_seed(777)
        with (
            patch("models.meanflow.sample_two_timesteps", return_value=(t, r)),
            patch("torch.randn_like", return_value=e),
        ):
            MeanFlow.forward_with_loss(ref, e - y, lab).backward()
        expected = vector()
        rel = (expected - actual).norm() / expected.norm()
        print("official MF rel grad error", is_diag, rel.item())
        assert rel < 0.0005
    for arm in ["weak", "layer2"]:
        _, groups, pos = batches_by_arm[arm]
        g = groups[0]
        n = len(g[0])
        uniform = arm == "layer2"
        net.zero_grad(set_to_none=True)
        pack = collect(net, g, pos, cnn, stats, 4, uniform, 1240)
        backward(net, pack, pos, TARGET, check=True)
        actual = vector()
        net.zero_grad(set_to_none=True)
        chunks = {k: [] for k in TARGET}
        for i, sl in enumerate(batches(n, 4)):
            sub = tuple(v[sl] for v in g)
            key = 1240 + i * 2
            fi = field(net, sub, pos, False, key)
            fu = field(net, sub, pos, True, key) if uniform else None
            for k, c in coeffs(sub, pos, cnn, stats, uniform).items():
                chunks[k].append(residual(c, fi, select(sub[1], pos), fu).double())
        loss = 0
        for k, parts in chunks.items():
            q = torch.cat(parts).flatten(1)
            gram = q @ q.T
            val = (gram.sum() - gram.diag().sum()) / (n * (n - 1) * q.shape[1])
            torch.testing.assert_close(val, pack[1][k])
            loss = loss + TARGET[k] * val
        loss.backward()
        expected = vector()
        rel = (expected - actual).norm() / expected.norm()
        print(arm, "vs pairwise autograd rel grad error", rel.item())
        assert rel < 0.0005
    a = torch.linspace(0.01, 0.98, 99, dtype=torch.double, requires_grad=True)
    logf = -0.5 * ((torch.logit(a) + 2) / 2) ** 2 - a.log() - torch.log1p(-a)
    torch.testing.assert_close(score(a), torch.autograd.grad(logf.sum(), a)[0])
    assert lr(1) == 1e-8 and abs(lr(10001) - 0.0006) < 1e-12

    from core import time_matrix, kernel_u

    t = torch.tensor(
        [.3, .55, .87, .99],
        dtype=torch.double,
        device=device,
    )

    r = t / 3

    A = torch.randn(
        4, 5, 7,
        dtype=t.dtype,
        device=device,
    )

    P = torch.randn_like(A)

    F = torch.randn(
        4, 3, 7,
        dtype=t.dtype,
        device=device,
        requires_grad=True,
    )

    M = time_matrix(t, r, use_is=True)

    # 行列の対称性
    torch.testing.assert_close(M, M.T)

    n = len(t)

    # 同一標本の項が除外されているか
    for block in (
        M[:n, :n],
        M[:n, n:],
        M[n:, :n],
        M[n:, n:],
    ):
        torch.testing.assert_close(
            block.diagonal(),
            torch.zeros_like(t),
        )

    # R = h*y - F の定数部分を0として確認
    val, grad = kernel_u(M, -F, A, P)

    expected_grad = torch.autograd.grad(
        val, F
    )[0]

    torch.testing.assert_close(
        grad,
        expected_grad,
        rtol=1e-8,
        atol=1e-10,
    )

    print(
        "Kernel gradient max error",
        (grad - expected_grad).abs().max().item(),
    )
    print("PASS")


if __name__ == "__main__":
    test("cuda" if torch.cuda.is_available() else "cpu")
