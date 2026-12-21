"""Read-only, index-aligned comparison. Can also run while a GPU job is running."""

import argparse
import fcntl
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

ARMS = {
    "mf": ("MeanFlow", "#224c78"),
    "weak": ("Weak / v0", "#bf4e2c"),
    "layer2": ("Weak / upper boundary", "#19816a"),
}


def read(path):
    if not path.exists():
        return pd.DataFrame()
    records = []
    for line in path.read_text().splitlines(keepends=True):
        if line.endswith("\n"):
            records.append(json.loads(line))
    return pd.DataFrame(records)


def report(root):
    dest = root / "plots"
    dest.mkdir(exist_ok=True)
    with (dest / "plot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _report(root, dest)


def _report(root, dest):
    streams = {}
    settings = None
    for arm in ARMS:
        folder = root / arm
        if not (folder / "settings.json").exists():
            continue
        cfg = json.loads((folder / "settings.json").read_text())
        common = {k: v for k, v in cfg.items() if k not in ["arm", "time_rule", "targets", "micro"]}
        if settings and settings != common:
            print("Skipping mixed settings. Use separate output roots.", flush=True)
            return
        settings = common
        for s in ("train", "updates", "probes", "fid"):
            df = read(folder / (s + ".jsonl"))
            if df.empty:
                continue
            df["arm"] = arm
            df["micro_used"] = cfg["micro"]
            history = folder / "micro_history.json"
            if history.exists():
                for item in reversed(json.loads(history.read_text())):
                    df.loc[df.step < item["first_step"], "micro_used"] = item["old"]
            if s == "train":
                df["seconds_sum"] = df.train_sec.cumsum()
                df["mean_step_sec"] = df.train_sec.rolling(100, min_periods=1).mean()
            streams.setdefault(s, []).append(df)
    if not streams:
        return
    tables = {k: pd.concat(v, ignore_index=True) for k, v in streams.items()}
    for k, t in tables.items():
        t.to_csv(dest / (k + ".csv"), index=False)

    def compare(df, name, index):
        pivot = df.drop(columns=["micro_used"]).set_index(index + ["arm"]).unstack("arm")
        if "mf" not in df.arm.unique():
            return
        for a in ["weak", "layer2"]:
            if a not in df.arm.unique():
                continue
            left = pivot.xs(a, level=1, axis=1)
            right = pivot.xs("mf", level=1, axis=1)
            (left - right).dropna(how="all").to_csv(dest / f"{name}_{a}_minus_mf.csv")

    for s in ("probes", "updates", "fid"):
        if s in tables:
            compare(tables[s], s, ["step"] if s == "updates" else ["step", "kind"])

    def panel(key, fields, filename, kind=None):
        if key not in tables:
            return
        df = tables[key]
        if kind:
            df = df[df.kind == kind]
        if df.empty:
            return
        nc = 2 if len(fields) <= 4 else 3
        nr = (len(fields) + nc - 1) // nc
        fig, axes = plt.subplots(
            nr, nc, figsize=(nc * 4.25, nr * 3.05), squeeze=False, layout="constrained"
        )
        for ax, (k, title) in zip(axes.flat, fields, strict=False):
            for arm, (label, color) in ARMS.items():
                if k not in df:
                    continue
                d = df.loc[(df.arm == arm) & df[k].notna()]
                if d.empty:
                    continue
                ax.plot(
                    d.step,
                    d[k],
                    color=color,
                    lw=1.4,
                    label=label,
                    marker="o" if len(d) < 15 else None,
                    ms=3,
                )
            if k in (
                "grad_cos",
                "to_old16",
                "update_cos",
                "d_diag",
                "d_point",
                "d_split",
                "d_gap16",
            ):
                ax.axhline(0, color="0.5", lw=0.6)
            if df.step.max() >= 10000:
                ax.axvline(10000, color=".55", lw=0.7, ls="--")
            ax.set(title=title, xlabel="Optimizer update")
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.grid(axis="y", color=".9")
            ax.spines[["top", "right"]].set_visible(False)
        for ax in list(axes.flat)[len(fields) :]:
            ax.remove()
        if axes.flat[0].lines:
            axes.flat[0].legend(fontsize=8, frameon=False)
        if settings["smoke"]:
            fig.suptitle("Synthetic smoke test only")
        fig.savefig(dest / (filename + ".png"), dpi=160)
        plt.close(fig)

    common = [
        ("diag", "Instantaneous velocity MSE"),
        ("point", "Sampled identity MSE, r=t/2"),
        ("split", "Direct vs split map MSE"),
        ("gap16", "1 vs 16 NFE MSE"),
        ("hf_cos", "High-pass cosine, 1 vs 16"),
        ("diversity", "Pixel variance / test variance"),
    ]
    for kind in ("raw", "ema"):
        panel("probes", common, "learning_" + kind, kind)
        panel(
            "probes",
            [("heldout_U_" + m, "Held-out v0 U / " + m) for m in ["H", "L", "LOW"]]
            + [("hf_ratio", "High-pass power ratio, 1 / 16")],
            "weak_" + kind,
            kind,
        )
        panel(
            "probes",
            [
                ("heldout_U_G_rt_H", "G / RGB high"),
                ("heldout_U_G_rt_L", "G / Layer2"),
                ("heldout_U_G_rt_LOW", "G / RGB low"),

                ("heldout_U_K_H", "Kernel / RGB high"),
                ("heldout_U_K_L", "Kernel / Layer2"),
                ("heldout_U_K_LOW", "Kernel / RGB low"),
            ],
            "weak_kernel_" + kind,
            kind,
        )

        panel(
            "probes",
            [
                ("point", "Interior identity residual"),
                ("point_01_diag", "Endpoint identity residual"),
                ("gap16", "1 vs 16 NFE MSE"),
                ("diversity", "Pixel variance ratio"),
            ],
            "endpoint_" + kind,
            kind,
        )
        for name in ["diag", "point", "split"]:
            panel(
                "probes",
                [(name + "_t" + str(i), f"{name}  /  t = {i / 10}") for i in (1, 3, 5, 7, 9)],
                name + "_by_t_" + kind,
                kind,
            )
    panel(
        "train",
        [
            ("diag_grad", "Diagonal gradient norm"),
            ("off_grad", "Off-diagonal gradient norm"),
            ("grad_cos", "Gradient cosine"),
            ("mean_step_sec", "Training seconds / step (100 avg)"),
            ("peak_GiB", "Peak allocated GiB"),
            ("long_fraction", "Share of h >= 0.9 among off-diag."),
        ],
        "gradients",
    )
    panel(
        "updates",
        [
            ("d_diag", "Change in diagonal MSE"),
            ("d_point", "Change in sampled identity MSE"),
            ("d_split", "Change in split MSE"),
            ("to_old16", "Change in distance to old 16 NFE (MSE)"),
            ("update_cos", "Update cosine toward old 16 NFE"),
            ("displacement", "RMS change in 1 NFE"),
        ],
        "one_update",
    )
    if "fid" in tables:
        p = tables["fid"].pivot(index=["step", "arm"], columns="kind", values="fid").reset_index()
        tables["fid_by_kind"] = p
        panel("fid_by_kind", [("raw", "1 NFE FID / raw"), ("ema", "1 NFE FID / EMA")], "fid")
    print("plots and CSV:", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
