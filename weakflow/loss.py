import math
import torch
from .time_sampling import bc, off_time_score


def adaptive_error(sq, cfg):
    return sq / (sq.detach() + cfg["norm_eps"]) ** cfg["norm_p"]


def color_edge_directions(m, d, generator):

    side, window = 32, 8
    if d != 3 * side * side or m < 2 or m % 2:
        raise ValueError("color/edge features require RGB 32x32 and an even count >= 2")
    
    half = m // 2
    device = generator.device
    rng = dict(device=device, generator=generator)

    # 各関数が見る8×8領域を、32×32画像の中から選ぶ
    axis = torch.arange(side, device=device)
    top, left = torch.randint(side - window + 1, (2, m, 1, 1), **rng)
    row = axis[None, :, None] - top
    col = axis[None, None, :] - left
    patch = (row >= 0) & (row < window) & (col >= 0) & (col < window)

    # 前半64本：領域内の R-G、G-B、B-R のいずれかを測る
    palette = torch.tensor(
        [[1, -1, 0], [0, 1, -1], [-1, 0, 1]],
        dtype = torch.float64,
        device = device,
    )
    channels = palette[torch.randint(3, (half,), **rng)]
    color = channels[:, :, None, None] * patch[:half, None]

    vertical = torch.randint(2, (half, 1, 1), **rng).bool()
    positive = torch.where(
        vertical,
        col[half:] < window // 2,
        row[half:] < window // 2,
    )

    signed_patch = patch[half:] * (2 * positive.to(torch.float64) - 1)
    edge = signed_patch[:, None].expand(-1, 3, -1, -1)

    wz = torch.cat((color, edge), dim=0).flatten(1)
    return torch.nn.functional.normalize(wz, dim=1)

def draw_comparison_features(d, cfg, generator):
    device = generator.device
    m = cfg["features"]

    normal = lambda *shape: torch.randn(
        *shape,
        device=device,
        generator=generator,
        dtype=torch.float64,
    )

    if "color_loss_share" in cfg:
        share = float(cfg["color_loss_share"])
        if not 0 <= share <= 1:
            raise ValueError("color_loss_share must be in [0, 1]")
        wz = color_edge_directions(m, d, generator) * cfg["spatial_scale"]

        amplitude = wz.new_empty(m)
        amplitude[:m // 2] = math.sqrt(2 * share) #色
        amplitude[m // 2:] = math.sqrt(2 * (1 - share)) #輪郭
    else:
        wz = normal(m, d) * (cfg["spatial_scale"] / math.sqrt(d))
        amplitude = 1.0

    return (
        wz,
        normal(m) * cfg["time_scale"],
        normal(m) * cfg["time_scale"],
        torch.rand(m, device=device, generator=generator, dtype=torch.float64) * (2 * math.pi),
        amplitude,
    )


def weak_summary(model, z, y, t, r, features, cfg, transform=None):
    arm = cfg.get("study_arm", "A_original")
    use_r0 = arm in {"D_r0_zero", "E_r0_upper"}
    use_upper = arm == "E_r0_upper"

    # F_theta = (t-r) u_theta(z,r,t)
    f = (bc(t - r) * model(z, r, t, aug_cond=None)).flatten(1).double()

    zz = z.flatten(1).double()
    yy = y.flatten(1).double()
    tt = t.double()[:, None]
    rr = r.double()[:, None]

    wz, wr, wt, phase, amplitude = features
    angle = zz @ wz.T + rr * wr + tt * wt + phase

    # psi と、条件付き直線 z_t=x+t*y に沿った微分
    psi = amplitude * angle.cos()
    dpsi = -amplitude * angle.sin() * (yy @ wz.T + wt)

    if use_upper:
        # E: phi=psi。上端でも消えない。
        phi = psi
        aphi = dpsi
    else:
        # A, B, C, D: phi=(1-t)*psi
        phi = (1 - tt) * psi
        aphi = -psi + (1 - tt) * dpsi

    if not use_r0:
        # A, B, C: リポジトリの元の時間密度を使う。
        # D, E: t は一様なので、この項はゼロ。
        aphi = aphi + off_time_score(rr, tt, cfg) * phi

    if transform is not None:
        # C: テスト関数軸に T_train を掛ける。
        # S と Q を作る前に、両方の係数を変換する。
        aphi = aphi @ transform.T
        phi = phi @ transform.T

    # 内部項 K_i = aphi_i ⊗ f_i + phi_i ⊗ y_i
    s = aphi.T @ f + phi.T @ yy
    q = (
        aphi.square() * f.square().sum(1)[:, None]
        + phi.square() * yy.square().sum(1)[:, None]
        + 2 * aphi * phi * (f * yy).sum(1)[:, None]
    ).sum()

    if use_upper:
        # E: 内部点と同じ画像・ノイズの組から上端 e を復元する。
        e = z + bc(1 - t) * y
        zero = torch.zeros_like(r)
        one = torch.ones_like(t)

        # r=0, t=1 なので F_theta(e,0,1) = u_theta(e,0,1)
        f1 = model(e, zero, one, aug_cond=None).flatten(1).double()
        angle1 = e.flatten(1).double() @ wz.T + wt + phase
        boundary = -amplitude * angle1.cos()

        # K_i に boundary_i ⊗ f1_i を足す。
        s = s + boundary.T @ f1

        # Q は「内部項＋境界項」の二乗。
        # 境界項の二乗と、内部の2項との交差項をすべて足す。
        q = q + (
            boundary.square() * f1.square().sum(1)[:, None]
            + 2 * aphi * boundary * (f * f1).sum(1)[:, None]
            + 2 * phi * boundary * (yy * f1).sum(1)[:, None]
        ).sum()

    return s, q



def backward_comparison(
    model, batch, cfg, feature_rng, fixed_features=None, transform=None
):

    z, y, t, r = batch
    device = z.device

    b, d = len(z), z[0].numel()
    nd, no = b // 2, b - b // 2
    mb = cfg["micro_batch"]

    # objective、対角MSE、弱U統計量
    metrics = torch.zeros(3, device=device, dtype=torch.float64)

    # ① 添付版と同じ適応重み付き対角損失
    for start in range(0, nd, mb):

        sl = slice(start, min(start + mb, nd))

        error = model(z[sl], t[sl], t[sl], aug_cond=None) - y[sl]

        sq = error.flatten(1).square().sum(1)
        loss = adaptive_error(sq, cfg).sum() / b
        loss.backward()

        metrics[0] += loss.detach()
        metrics[1] += (sq.detach().double().sum() / (nd * d))

    # ② 非対角512組全体の弱損失
    # 全サンプル・両方の計算で同じテスト関数を使用する。
    if fixed_features is None:
        features = draw_comparison_features(d, cfg, feature_rng)
    else:
        features = fixed_features

    s_all = torch.zeros(cfg["features"], d, device=device, dtype=torch.float64)
    q_all = torch.zeros((), device=device, dtype=torch.float64)

    # 1回目：勾配を保持せず、全非対角サンプルを集計。
    with torch.no_grad():

        for start in range(nd, b, mb):

            sl = slice(start, min(start + mb, b))

            s, q = weak_summary(model, z[sl], y[sl], t[sl], r[sl], features, cfg, transform=transform)

            s_all += s
            q_all += q

    denominator = no * (no - 1) * cfg["features"] * d

    weak_value = (s_all.square().sum() - q_all) / denominator

    # 添付版の非対角配分1/2を維持し、重み20を掛ける。
    factor = (no / b) * cfg["lambda_off"]

    # 2回目：全非対角サンプルのU統計量と同じ勾配を計算。
    for start in range(nd, b, mb):
      
        sl = slice(start, min(start + mb, b))

        s, q = weak_summary(model, z[sl], y[sl], t[sl], r[sl], features, cfg, transform=transform)

        surrogate = (2 * (s_all * s).sum() - q) / denominator

        (factor * surrogate).backward()

    # 表示には本来のU統計量を使う。
    metrics[0] += factor * weak_value
    metrics[2] = weak_value

    return metrics
