"""Weak G(r,t), seed 0. Use a fresh output root, separate from the original F run."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

RUNTIME = Path(__file__).resolve().parent / "runtime"
CODE = "f899dbe84e837c512a29e1eabcdecd900abc7a8e9615beceabe9d020380c171d"
CALIBRATION_MICRO = 32
TRAIN_MICRO = 128
HISTORY = [dict(first_step=1, old=CALIBRATION_MICRO, new=TRAIN_MICRO)]


def check_source():
    # Same set and ordering as runtime/train.py. Preserve the original file bytes.
    files = sorted(RUNTIME.rglob("*.py"))
    digest = hashlib.sha256(b"".join(
        f.read_bytes() for f in files if f.name not in ("report.py", "verify.py", "sampling.py")
    )).hexdigest()
    if digest != CODE:
        raise SystemExit(f"Training source mismatch: {digest}. Check files and LF endings.")
    print("Training SHA-256 OK", digest)


def check_run(folder):
    # Read only JSON metadata. Never open a checkpoint or touch the running job.
    cfg = json.loads((folder / "settings.json").read_text())
    expected = dict(
        arm="weak", seed=0, micro=TRAIN_MICRO, batch=1024, steps=20000, fid_n=50000,
        smoke=False, time_rule="v0", weak_delay=0, weak_ramp=0, code=CODE,
        lr=0.0006, lr_initial=1e-8, warmup=10000, adam=[0.9, 0.999], weight_decay=0,
        ema=0.99995, period=16, checkpoint_every=2000, probe_every=200,
        base_time=dict(tr_sampler="v0", P_mean_t=-2., P_std_t=2., P_mean_r=-2.,
                       P_std_r=2., ratio=0.75, norm_eps=0.001, norm_p=0.75),
        torch="2.7.1+cu118",
        model=dict(img_resolution=32, in_channels=3, out_channels=3, channel_mult_noise=2,
                   resample_filter=[1, 3, 3, 1], channel_mult=[2, 2, 2], encoder_type="standard",
                   decoder_type="standard", dropout=0.2, augment_dim=6),
        targets=dict(H=0.35, L=0.35, LOW=0.30),
    )
    errors = [k for k, v in expected.items() if cfg.get(k) != v]
    if json.loads((folder / "micro_history.json").read_text()) != HISTORY:
        errors.append("micro_history")
    if errors:
        raise SystemExit("Run mismatch: " + ", ".join(errors))
    print("Run settings and micro history OK", folder)


def run(args):
    import fcntl
    sys.path.insert(0, str(RUNTIME))
    import train
    from core import calibrate

    def calibrate_at_32(net, cnn, stats, draw_fn, micro, uniform, repeats=3):
        return calibrate(net, cnn, stats, draw_fn, CALIBRATION_MICRO, uniform, repeats)

    args.arm, args.seed, args.micro, args.fid = "weak", 0, TRAIN_MICRO, 50000
    print(
        "Weak G(r,t): H/L/LOW, "
        "fixed polynomial + RBF time kernel, "
        "importance sampling",
        flush=True,
    )
    group = "smoke" if args.smoke else "experiments"
    folder = args.out / group / "seed_0" / args.arm
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.smoke:
            if args.resume:
                check_run(folder)
            else:
                if any((folder / name).exists() for name in
                       ("settings.json", "latest.pt", "train.jsonl")):
                    raise SystemExit("Existing weak run. Use --resume or another --out.")
                # Only override initialization. The original trainer controls every update.
                from core import MIX, SHIFT, ELL, LAMBDA_K

                train.dump(
                    folder / "weak_form.json",
                    dict(
                        form="G - z_r",

                        basis=[
                            "1",
                            "2t-1",
                            "2r-1",
                            "(2t-1)(2r-1)",
                        ],

                        time_kernel="polynomial4_plus_rbf",

                        kernel_length=ELL,
                        kernel_weight=LAMBDA_K,

                        importance_sampling=True,
                        proposal_mix=MIX,
                        proposal_shift=SHIFT,

                        target_distribution="v0_logit_normal",

                        common_probe="heldout_U_*",
                        g_probe="heldout_U_G_rt_*",
                        kernel_probe="heldout_U_K_*",

                        code=CODE,
                    ),
                )
                train.dump(folder / "micro_history.json", HISTORY)
                train.calibrate = calibrate_at_32
        try:
            train.train_arm(args, folder)
        finally:
            train.calibrate = calibrate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/data"))
    parser.add_argument("--out", type=Path, default=Path("/out"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="two small synthetic CPU updates")
    parser.add_argument("--check", action="store_true", help="check training source only")
    parser.add_argument("--check-run", type=Path, help="also verify saved weak metadata")
    options = parser.parse_args()
    check_source()
    if options.check_run:
        check_run(options.check_run)
    elif not options.check:
        run(options)
