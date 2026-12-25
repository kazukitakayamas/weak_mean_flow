"""Portable, standard-library launcher for the frozen 14k MF experiment."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

WEIGHTS = "step_014000.pt"
ARCHIVE = "mf14k_run.zip"
CODE = ("analysis1/intervene.py", "analysis1/summarize.py", "analysis1/test_analysis.py",
        "analysis1/README.md", "runtime/core.py", "runtime/measure.py",
        "runtime/models/__init__.py", "runtime/models/unet.py", "runtime/models/groupnorm.py",
        "runtime/models/augment.py", "runtime/models/time_sampler.py", "runtime/models/LICENSE")


def build(root, target):
    with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as z:
        z.write(root / "analysis1/launch.py", "__main__.py")
        for name in CODE:
            z.write(root / name, name)


def pack(source, weights, target):
    if weights.name != WEIGHTS or not weights.is_file():
        raise ValueError("Place " + WEIGHTS + " next to the ZIP or pass its path after pack")
    with zipfile.ZipFile(weights) as pt:
        if not any(n.endswith("/data.pkl") for n in pt.namelist()):
            raise ValueError("Expected a torch.save archive")
    if target.exists():
        raise FileExistsError(f"{target} already exists. Move it first.")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / ARCHIVE
        with zipfile.ZipFile(source) as src, zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED,
                                                           compresslevel=1) as dst:
            for name in ("__main__.py",) + CODE:
                dst.writestr(name, src.read(name))
            digest = hashlib.sha256()
            with weights.open("rb") as f, dst.open(WEIGHTS, "w", force_zip64=True) as out:
                for block in iter(lambda: f.read(1024*1024), b""):
                    digest.update(block)
                    out.write(block)
            dst.writestr("weights.sha256", digest.hexdigest())
        check(staged)
        staged.rename(target)
    print("Packed", target.resolve(), target.stat().st_size, "bytes")


def check(source):
    with zipfile.ZipFile(source) as z:
        for name in ("__main__.py",) + CODE:
            z.read(name)
        if WEIGHTS not in z.namelist():
            raise ValueError("Run pack first")
        digest = hashlib.sha256()
        with z.open(WEIGHTS) as src:
            for block in iter(lambda: src.read(1024*1024), b""):
                digest.update(block)
        if digest.hexdigest() != z.read("weights.sha256").decode():
            raise ValueError("Weight digest mismatch")
        print("Archive OK", WEIGHTS, digest.hexdigest(), flush=True)


def execute(source, args):
    check(source)
    root = args.work.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cache = root / "cache"
    cache.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=root, prefix="run-"))
    print("Run directory", run, flush=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        app = Path(tmp)
        with zipfile.ZipFile(source) as z:
            for name in CODE + (WEIGHTS, "weights.sha256"):
                z.extract(name, app)
        options = ["--reference", args.reference, "--n", str(args.n), "--seed", str(args.seed),
                   "--rms", str(args.rms), "--micro", str(args.micro), "--kind", args.kind,
                   "--download"]
        if args.memory_gib is not None:
            options.extend(["--memory-gib", str(args.memory_gib)])
        if args.local:
            cmd = [sys.executable, str(app / "analysis1/intervene.py"), str(app / WEIGHTS),
                   "--data", str(cache / "data"), "--out", str(run / "results")]
            env = dict(os.environ, TORCH_HOME=str(cache / "torch"))
        else:
            if args.gpu < 0 or not shutil.which("docker"):
                raise RuntimeError("Specify an available GPU and install Docker, or use --local")
            user = os.environ.get("USER", "user")
            cmd = ["docker", "run", "--rm", "--gpus", f"device={args.gpu}",
                   "--user", f"{os.getuid()}:{os.getgid()}", "-e", f"USER={user}",
                   "-e", f"LOGNAME={user}", "-e", "HOME=/cache", "-e", "TORCH_HOME=/cache/torch",
                   "-e", "PYTHONDONTWRITEBYTECODE=1", "-v", f"{app}:/bundle:ro",
                   "-v", f"{cache}:/cache", "-v", f"{run}:/results", args.image,
                   "python", "-u", "/bundle/analysis1/intervene.py", "/bundle/"+WEIGHTS,
                   "--data", "/cache/data", "--out", "/results/results", "--device", "cuda"]
            env = os.environ.copy()
        subprocess.run(cmd + options, check=True, env=env)
        result = run / "results"
        if not (result / "step_014000/DONE").exists():
            raise RuntimeError("Incomplete run")
        target = run / "mf14k_results.zip"
        with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as z:
            for name in ("settings.json", "step_014000/interventions.csv",
                         "step_014000/routes.png", "step_014000/source.json"):
                z.write(result/name, name)
            z.write(app / "weights.sha256", "weights.sha256")
        print("Results (no model weights):", target, flush=True)


def main():
    source = Path(sys.argv[0]).resolve()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("build").add_argument("target", type=Path)
    sub.add_parser("pack").add_argument("weights", type=Path, nargs="?", default=source.with_name(WEIGHTS))
    sub.add_parser("check")
    run = sub.add_parser("run")
    group = run.add_mutually_exclusive_group(required=True)
    group.add_argument("--local", action="store_true")
    group.add_argument("--gpu", type=int, help="Linux Docker GPU index")
    run.add_argument("--image", default="mf20k-" + os.environ.get("USER", "user") + ":v0")
    run.add_argument("--work", type=Path, default=Path("mf14k_work"))
    run.add_argument("--rms", type=float, default=.02)
    run.add_argument("--reference", choices=("nfe16", "ode"), default="nfe16")
    run.add_argument("--kind", choices=("raw", "ema"), default="raw")
    run.add_argument("--seed", type=int, default=557734)
    run.add_argument("--micro", type=int, default=8)
    run.add_argument("--n", type=int, default=5000)
    run.add_argument("--memory-gib", type=float)
    args = parser.parse_args()
    if args.mode == "build":
        build(Path(__file__).resolve().parents[1], args.target)
    elif args.mode == "pack":
        pack(source, args.weights, source.with_name(ARCHIVE))
    elif args.mode == "check":
        check(source)
    else:
        execute(source, args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, RuntimeError, zipfile.BadZipFile) as exc:
        sys.exit("Error: " + str(exc))
