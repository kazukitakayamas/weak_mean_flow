"""CIFAR-10で弱形式MeanFlowのResNet18 layer2とlayer3を比較する。"""


from pathlib import Path
from copy import deepcopy
from functools import cache
from unittest.mock import patch
import argparse
import fcntl
import subprocess
import tempfile
import hashlib
import json
import os
import sys
import time

ROOT = Path("/workspace/WeakMeanFlow")
OUTPUT_ROOT = Path(os.environ.get("WEAKFLOW_OUTPUT_ROOT", str(ROOT / "weak_study")))
SEED = 42
GPU_FOR_LAYER = {"layer2": 0, "layer3": 1}
STEPS = 7000
EVAL_STEPS = (2000, 4000, 5000, 7000)
BATCH, N_POS = 1024, 64
MICRO, FORWARD_MICRO = 16, 32
MICRO_CANDIDATES = ((8, 16), (16, 32), (32, 64), (64, 128))
WARMUP, RAMP = 500, 500
TARGET = {"H": 0.35, "L": 0.35, "LOW": 0.30}
CAL_BATCHES, CAL_REPEATS = 32, 3
EMA_DECAY = 0.999
FID_N, FID_BS = 10_000, 32
NFES = (1, 2, 4, 8, 16)

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ["HF_HOME"] = str(ROOT / "cache/huggingface")
os.environ["TORCH_HOME"] = str(ROOT / "cache/torch")
REV = "c4530dab4f723b91a520703021854da2b3f4b308"
REPO = Path(os.environ.get("WEAKFLOW_REPO", Path(__file__).resolve().parent)).resolve()
if not (REPO / "configs/weak_logitnormal_w20.yaml").is_file():
    raise SystemExit("固定版リポジトリの場所を環境変数 WEAKFLOW_REPO に指定してください。")
sys.path.insert(0, str(REPO))


# データと区間のサンプリング
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import yaml
from datasets import load_dataset
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.utils import save_image
from weakflow import evaluation
from weakflow.loss import adaptive_error
from weakflow.model import MeanFlowNet, GroupNorm
from weakflow.time_sampling import bc, draw_comparison_batch

if not torch.cuda.is_available():
    raise SystemExit("CUDA GPUが利用できません。PyTorch環境とGPUの割り当てを確認してください。")
dev = torch.device("cuda")
cfg = yaml.safe_load((REPO / "configs/weak_logitnormal_w20.yaml").read_text())
cfg["batch_size"] = BATCH
settings = dict(revision=REV, seed=SEED, batch=BATCH, positions=N_POS, warmup=WARMUP,
                ramp=RAMP, targets=TARGET, feature_batches=CAL_BATCHES, repeats=CAL_REPEATS,
                ema=EMA_DECAY, fid_n=FID_N, fid_bs=FID_BS, config=cfg)
run_key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]


OUT: Path

def save_checkpoint(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)

data_file = ROOT / "data/cifar10_train_uint8.pt"
def prepare_inputs():
    if not data_file.exists():
        data_file.parent.mkdir(parents=True, exist_ok=True)
        dataset = load_dataset("uoft-cs/cifar10", split="train")
        data = torch.from_numpy(np.stack([np.asarray(im) for im in dataset["img"]])).permute(0, 3, 1, 2).contiguous()
        save_checkpoint(data, data_file)
    # 初回ダウンロードを親で済ませ、2ワーカーの同時書き込みを避ける。
    from torchmetrics.image.fid import FrechetInceptionDistance
    ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)
    FrechetInceptionDistance(normalize=True, reset_real_features=False)


def draw(seed, size=BATCH):
    torch.manual_seed(seed)
    batch = draw_comparison_batch(dict(cfg, batch_size=size), images, dev)
    groups = []


    for group_id, start in enumerate((size // 2, 3 * size // 4)):
        z, y, t_old, _ = (v[start:start + size // 4] for v in batch)
        x, e = z - bc(t_old) * y, z + bc(1 - t_old) * y
        r = torch.zeros_like(t_old) if group_id == 0 else 0.9 * torch.rand_like(t_old)
        t = r + (1 - r) * torch.rand_like(r)
        groups.append((x + bc(t) * y, y, t, r, e))

    pos = torch.randperm(1024, device=dev)[:N_POS]
    return batch, groups, pos


# テスト関数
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

@torch.no_grad()
def feature_stats(cnn):

    total = squares = count = 0
    for j in range(CAL_BATCHES):
        _, groups, _ = draw(731300 + j, 128)

        for z, *_ in groups:
            h = cnn(z).double()
            total = total + h.sum((0, 2, 3), keepdim=True)
            squares = squares + h.square().sum((0, 2, 3), keepdim=True)
            count += h.shape[0] * h.shape[2] * h.shape[3]

    mean = total / count
    std = (squares / count - mean.square()).clamp_min(0).sqrt()
    return mean.float(), std.clamp_min(max(.01 * std.median().item(), 1e-5)).float()

def select(z, pos):
    return z.flatten(2).index_select(2, pos)

def rgb_bands(z, pos):

    avg5 = F.avg_pool2d(z, 5, 1, 2, count_include_pad=False)
    avg13 = F.avg_pool2d(z, 13, 1, 6, count_include_pad=False)
    return select(z - avg5, pos), select(torch.cat([avg5 - avg13, avg13], 1), pos)

def timed(h, dh, he, t, r):
    g, length = (2 * t - 1)[:, None, None], (1 - r)[:, None, None]
    return (length * torch.cat([dh, 2 * h + g * dh], 1),
            length * torch.cat([h, g * h], 1), -torch.cat([he, he], 1))

def pixel_grid(pos):
    # align_corners=False の画素中心。選んだ位置だけを双線形補間する。
    xy = torch.stack((pos % 32, pos // 32), dim=-1)
    return ((xy.float() + .5) / 16 - 1).reshape(1, -1, 1, 2)

def cnn_maps(z, y, e, cnn, stats):
    h, dh = torch.func.jvp(cnn, (z,), (y,))
    mean, std = stats
    return (h - mean) / std, dh / std, (cnn(e) - mean) / std

def coefficients(group, pos, grid, maps):
    z, y, t, r, e = group
    high, low = zip(*(rgb_bands(v, pos) for v in (z, y, e)))
    def spatial(v):
        return F.grid_sample(v, grid.expand(len(v), -1, -1, -1), mode="bilinear",
                             padding_mode="border", align_corners=False).squeeze(-1)
    return {"H": timed(*high, t, r), "L": timed(*(spatial(v) for v in maps), t, r),
            "LOW": timed(*low, t, r)}


# 対角損失と弱損失
def field(net, z, r, t, pos):
    return (t - r)[:, None, None] * select(net(z, r, t), pos)

def diag_backward(net, batch, backward_bs):
    z, y, t, _ = batch
    n = len(z) // 2
    total = z.new_zeros(())

    for start in range(0, n, backward_bs):
        sl = slice(start, min(start + backward_bs, n))
        err = (net(z[sl], t[sl], t[sl]) - y[sl]).flatten(1).square().sum(1)
        (adaptive_error(err, cfg).sum() / len(z)).backward()
        total += err.detach().sum()
    return total.item() / (n * z[0].numel())

@torch.no_grad()
def collect(net, group, pos, cnn, stats, forward_bs):
    n = len(group[0])
    grid = pixel_grid(pos)
    compact, sums, squares = [], {}, {}
    def residual(coeff, fi, y, fu):
        a, p, b = coeff
        return a[:, :, None] * fi[:, None] + p[:, :, None] * y[:, None] + b[:, :, None] * fu[:, None]

    for start in range(0, n, forward_bs):
        sub = tuple(v[start:start + forward_bs] for v in group)
        z, y, t, r, e = sub
        fi = field(net, z, r, t, pos)
        fu = field(net, e, r, torch.ones_like(t), pos)
        maps = cnn_maps(z, y, e, cnn, stats)
        y_pos = select(y, pos)
        for m, coeff in coefficients(sub, pos, grid, maps).items():
            k = residual(coeff, fi, y_pos, fu).double()
            sums[m] = sums.get(m, 0) + k.sum(0)
            squares[m] = squares.get(m, 0) + k.square().sum()
        compact.append((sub, maps, fi, y_pos, fu))
        del k, coeff

    # 全標本の和が確定してから、各標本の内部・上端に返す勾配だけを残す。
    grads = {m: [] for m in sums}
    for sub, maps, fi, y_pos, fu in compact:
        for m, coeff in coefficients(sub, pos, grid, maps).items():
            a, _, b = coeff
            k = residual(coeff, fi, y_pos, fu)
            s = sums[m]
            du = 2 * (s - k.double()) / (n * (n - 1) * s.numel())
            gi = (du * a[:, :, None]).sum(1).float()
            gu = (du * b[:, :, None]).sum(1).float()
            grads[m].append(torch.stack((gi, gu), dim=1))
    values = [(s.square().sum() - squares[m]) / (n * (n - 1) * s.numel()) for m, s in sums.items()]
    return group, {m: torch.cat(parts) for m, parts in grads.items()}, dict(zip(sums, torch.stack(values).tolist()))

def weak_backward(net, pack, pos, weights, backward_bs):
    (z, _, t, r, e), grads, _ = pack
    gi, gu = sum(w * grads[m] for m, w in weights.items()).unbind(1)
    for start in range(0, len(z), backward_bs):
        sl = slice(start, start + backward_bs)
        field(net, z[sl], r[sl], t[sl], pos).backward(gi[sl])
        field(net, e[sl], r[sl], torch.ones_like(t[sl]), pos).backward(gu[sl])

def calibrate(net, cnn, stats, backward_bs, forward_bs):
    ratios = {m: [] for m in TARGET}
    for j in range(CAL_REPEATS):
        batch, groups, pos = draw(883000 + j)
        net.zero_grad(set_to_none=True)
        diag_backward(net, batch, backward_bs)
        diag_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf")).item()
        packs = [collect(net, group, pos, cnn, stats, forward_bs) for group in groups]
        for name in TARGET:
            net.zero_grad(set_to_none=True)
            for pack in packs:
                weak_backward(net, pack, pos, {name: .25}, backward_bs)
            weak_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf")).item()
            ratios[name].append(weak_norm / diag_norm)
        del packs, pack
    return {m: target / float(np.median(ratios[m])) for m, target in TARGET.items()}

def choose_batches(net, cnn, stats, weak):
    if not MICRO_CANDIDATES:
        return MICRO, FORWARD_MICRO
    batch, groups, pos = draw(682013)
    # 同じ入力で通常の弱形式更新の forward/backward を比較。重みは更新しない。
    def trial(backward_bs, forward_bs):
        net.zero_grad(set_to_none=True)
        diag_backward(net, batch, backward_bs)
        if not weak:
            return
        for group in groups:
            pack = collect(net, group, pos, cnn, stats, forward_bs)
            weak_backward(net, pack, pos, TARGET, backward_bs)
            del pack
    print("batch timing:", "weak" if weak else "diagonal", flush=True)
    n_used = BATCH if weak else BATCH // 2
    results = []
    for backward_bs, forward_bs in MICRO_CANDIDATES:
        try:
            trial(backward_bs, forward_bs)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = time.perf_counter()
            for _ in range(2):
                trial(backward_bs, forward_bs)
            torch.cuda.synchronize()
            seconds = (time.perf_counter() - before) / 2
            peak = torch.cuda.max_memory_allocated() / 2**30
            results.append((seconds, backward_bs, forward_bs))
            print(f"back={backward_bs} forward={forward_bs}: {seconds:.3f} s, {n_used/seconds:.0f} samples/s, {peak:.2f} GiB", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"back={backward_bs} forward={forward_bs}: OOM", flush=True)
        net.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    if not results:
        raise RuntimeError("候補がすべてOOMでした。MICRO_CANDIDATES により小さい組を指定してください。")
    _, backward_bs, forward_bs = min(results)
    return backward_bs, forward_bs


# FIDと固定ノイズの生成画像
@torch.no_grad()
def update_ema(ema, net, step):
    decay = min(EMA_DECAY, (step - 1) / step)
    for avg, value in zip(ema.parameters(), net.parameters()):
        avg.lerp_(value, 1 - decay)
    for avg, value in zip(ema.buffers(), net.buffers()):
        avg.copy_(value)

@torch.no_grad()
def generate(net, e, N=1):
    z = e
    for i in range(N, 0, -1):
        t = z.new_full((len(z),), i / N)
        r = z.new_full((len(z),), (i - 1) / N)
        z = z - bc(t - r) * net(z, r, t)
    return z

@cache
def real_fid():
    return evaluation.prepare_real_fid(images, dev, bs=FID_BS)

@torch.no_grad()
def evaluate(models, folder, step):
    dest = folder / "eval" / f"step_{step:06d}"
    dest.mkdir(parents=True, exist_ok=True)
    table = dest / "fid.csv"
    rows = pd.read_csv(table).to_dict("records") if table.exists() else []
    done = {(row["weight"], row["nfe"]) for row in rows}
    noise = torch.randn(16, 3, 32, 32, generator=torch.Generator().manual_seed(SEED)).to(dev)
    if all((name, nfe) in done for name in models for nfe in NFES):
        return
    metric = real_fid().to(dev)
    # 固定版リポジトリのFIDにも、画像保存と同じ生成関数を使う。
    with patch.object(evaluation, "generate", generate):
        for name, model in models.items():
            for nfe in NFES:
                if (name, nfe) in done:
                    continue
                fid = evaluation.compute_fid(model, images, N=nfe, n=FID_N, bs=FID_BS, seed=SEED, real_fid=metric)
                grid = (generate(model, noise, nfe) / 2 + .5).clamp(0, 1)
                save_image(grid, dest / f"{name}_{nfe}nfe.png", nrow=4, padding=1)
                rows.append(dict(layer=folder.name, step=step, weight=name, nfe=nfe, FID=fid))
                tmp = table.with_suffix(".tmp")
                pd.DataFrame(rows).to_csv(tmp, index=False)
                tmp.replace(table)
                print(folder.name, step, name, nfe, "NFE", round(fid, 3), flush=True)

    metric.cpu()  # 通常学習中はInceptionをGPUに常駐させない


# 層ごとの学習
def native_groupnorm(module):
    for name, child in module.named_children():
        if isinstance(child, GroupNorm):
            norm = nn.GroupNorm(child.num_groups, child.weight.numel(), eps=child.eps)
            norm.load_state_dict(child.state_dict())
            setattr(module, name, norm)
        else:
            native_groupnorm(child)
    return module

def train_layer(layer, *, extra_backward=None, evaluate_checkpoint=evaluate, calibrate_weights=calibrate):
    folder = OUT / layer
    folder.mkdir(exist_ok=True)
    latest = folder / "latest.pt"
    cnn = make_cnn(layer)
    torch.manual_seed(SEED)
    net = native_groupnorm(MeanFlowNet(**cfg["model"])).to(dev).eval()
    ema = deepcopy(net).requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]), fused=True)
    start, weights, history = 0, None, []
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        start, weights, history = state["step"], state["weights"], state["history"]
        stats = tuple(v.to(dev) for v in state["feature_stats"])
        del state
    else:
        stats = feature_stats(cnn)
    print(layer, "start =", start, "channels =", stats[0].shape[1], flush=True)
    milestones = set(EVAL_STEPS) | {STEPS}
    if start in milestones:
        # Recover derived files if the previous run stopped just after committing latest.pt.
        snapshot = folder / f"step_{start:06d}.pt"
        if not snapshot.exists():
            os.link(latest, snapshot)
        table = folder / "training.csv"
        pd.DataFrame(history).to_csv(table.with_suffix(".tmp"), index=False)
        table.with_suffix(".tmp").replace(table)
        evaluate_checkpoint({"raw": net, "ema": ema}, folder, start)
    backward_bs, forward_bs = MICRO, FORWARD_MICRO
    for step in range(start + 1, STEPS + 1):
        warm_trial = step == max(2, start + 1) and step <= WARMUP
        weak_trial = step == max(start + 1, WARMUP + 1)
        if warm_trial or weak_trial:
            backward_bs, forward_bs = choose_batches(net, cnn, stats, weak=weak_trial)
            print(layer, "selected back/forward =", backward_bs, forward_bs, flush=True)
        if step == WARMUP + 1:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            cal_start = time.perf_counter()
            weights = calibrate_weights(net, cnn, stats, backward_bs, forward_bs)
            print(layer, "calibration", round(time.perf_counter() - cal_start, 2), "s",
                  round(torch.cuda.max_memory_allocated()/2**30, 2), "GiB, lambda =", weights, flush=True)
        measure = step in (start + 1, WARMUP + 1, WARMUP + 2) or step % 100 == 0
        if measure:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = time.perf_counter()
        batch, groups, pos = draw(SEED * 1000003 + step)
        for pg in opt.param_groups:
            pg["lr"] = cfg["lr"] * min(1, step / max(1, cfg["warmup_steps"]))
        opt.zero_grad(set_to_none=True)
        row = dict(step=step, backward_micro=backward_bs, forward_micro=forward_bs,
                   diag_mse=diag_backward(net, batch, backward_bs))
        if step > WARMUP:
            ramp = min(1, (step - WARMUP) / RAMP)
            active = {m: ramp * w / 4 for m, w in weights.items()}
            for label, group in zip(("0", "plus"), groups):
                pack = collect(net, group, pos, cnn, stats, forward_bs)
                weak_backward(net, pack, pos, active, backward_bs)
                row.update({f"U_{m}_{label}": value for m, value in pack[2].items()})
                del pack
        if extra_backward is not None:
            row.update(extra_backward(net, cnn, step, backward_bs, history))
        opt.step()
        update_ema(ema, net, step)
        history.append(row)
        if measure:
            torch.cuda.synchronize()
            seconds = time.perf_counter() - before
            n_used = BATCH if step > WARMUP else BATCH // 2
            row.update(seconds=seconds, samples_per_s=n_used/seconds, peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            print(f"{layer} {step}: {seconds:.3f} s/step, {row['samples_per_s']:.0f} samples/s, {row['peak_GiB']:.2f} GiB", flush=True)
        if step % 250 == 0 or step in milestones:
            state = dict(layer=layer, step=step, net_cfg=cfg["model"], model=net.state_dict(),
                         ema=ema.state_dict(), optimizer=opt.state_dict(), feature_stats=stats,
                         weights=weights, history=history)
            save_checkpoint(state, latest)
            if step in milestones:
                save_checkpoint(state, folder / f"step_{step:06d}.pt")
            table = folder / "training.csv"
            pd.DataFrame(history).to_csv(table.with_suffix(".tmp"), index=False)
            table.with_suffix(".tmp").replace(table)
        if step in milestones:
            opt.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            evaluate_checkpoint({"raw": net, "ema": ema}, folder, step)
            print("FID peak", round(torch.cuda.max_memory_allocated()/2**30, 2), "GiB", flush=True)


def launch(resume):
    if torch.cuda.device_count() < 2:
        raise SystemExit("GPUが2枚見える環境で起動してください。Dockerの場合は --gpus all を指定します。")
    base = OUTPUT_ROOT / "resnet_depth_gpu_v1" / run_key
    if resume is None:
        base.mkdir(parents=True, exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(prefix="beignet1_", dir=base)).resolve()
        (run_dir / "settings.json").write_text(json.dumps(settings, indent=2))
    else:
        run_dir = resume.resolve()
        if json.loads((run_dir / "settings.json").read_text()) != json.loads(json.dumps(settings)):
            raise SystemExit("再開先の学習設定が一致しません。")
    print("実験ディレクトリ:", run_dir, flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "cache-prepare.lock").open("a") as cache_lock:
        fcntl.flock(cache_lock, fcntl.LOCK_EX)
        prepare_inputs()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    procs = []
    try:
        for layer, idx in GPU_FOR_LAYER.items():
            device = visible.split(",")[idx].strip() if visible else str(idx)
            folder = run_dir / layer
            folder.mkdir(exist_ok=True)
            log_path = folder / "worker.log"
            print(f"GPU {idx} ({torch.cuda.get_device_name(idx)}) → {layer} | {log_path}", flush=True)
            with log_path.open("a") as log:
                procs.append(subprocess.Popen(
                    [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", layer, "--run-dir", str(run_dir)],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                    stdout=log, stderr=subprocess.STDOUT,
                ))
        failed = {layer: code for layer, proc in zip(GPU_FOR_LAYER, procs) if (code := proc.wait()) != 0}
        if failed:
            raise SystemExit(f"終了コード {failed}。該当層の worker.log を確認してください。")
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for proc in procs:
            proc.wait()
    tables = [pd.read_csv(p) for p in sorted(run_dir.glob("layer*/eval/step_*/fid.csv"))]
    if tables:
        print(pd.concat(tables).pivot(index=["step", "weight", "nfe"], columns="layer", values="FID"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, help="研究室で作成した実験ディレクトリを明示して再開")
    parser.add_argument("--worker", choices=GPU_FOR_LAYER, help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        OUT = args.run_dir
        with (OUT / args.worker / "worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            print(f"{args.worker}: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | CUDA {torch.version.cuda}", flush=True)
            images = torch.load(data_file, map_location="cpu", weights_only=True)
            train_layer(args.worker)
    else:
        launch(args.resume)

