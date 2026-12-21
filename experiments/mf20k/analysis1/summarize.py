"""Recompute descriptive statistics from the original MF audit without PyTorch."""
import argparse
import csv
import io
import json
import math
import statistics
import sys
import zipfile

BANDS = ("low", "mid", "high")


def read_csv(archive, name):
    with archive.open(name) as stream:
        yield from csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))


def summarize(archive, kind):
    with archive.open("settings.json") as f:
        settings = json.load(f)
    if settings["arm"] != "mf":
        raise ValueError("Use a baseline mf audit")
    scores, paths = {}, {}
    for row in read_csv(archive, "quality.csv"):
        if row["kind"] == kind and row["route"] in ("1", "16"):
            key = int(row["step"]), row["route"]
            if key in scores:
                raise ValueError(f"Duplicate score {key}")
            scores[key] = int(row["n"]), float(row["fid"])
    for row in read_csv(archive, "path.csv"):
        if row["kind"] != kind:
            continue
        step, i = int(row["step"]), int(row["sample"])
        power = [float(row["err_" + band]) for band in BANDS]
        if not math.isclose(sum(power), float(row["gap16"]), rel_tol=2e-5, abs_tol=1e-10):
            raise ValueError(f"Band powers do not sum to gap16 at {step}, sample {i}")
        group = paths.setdefault(step, {})
        if i in group:
            raise ValueError("Duplicate sample")
        group[i] = power
    if not paths or set(scores) != {(step, route) for step in paths for route in ("1", "16")}:
        raise ValueError("Missing or unmatched checkpoints")
    previous = None
    result = []
    for step, group in sorted(paths.items()):
        n, one = scores[step, "1"]
        n16, multi = scores[step, "16"]
        if n != n16 or not math.isfinite(one + multi):
            raise ValueError("Inconsistent FID data")
        if previous is not None and group.keys() != previous.keys():
            raise ValueError("Sample indices changed")
        row = dict(step=step, kind=kind, n_fid=n, n_paired=len(group),
                   fid1=one, fid16=multi, fid_gap=one-multi)
        for j, band in enumerate(BANDS):
            row[band] = statistics.fmean(a[j] for a in group.values())
            row[band + "_decreased"] = "" if previous is None else sum(
                a[j] < previous[i][j] for i, a in group.items())
        row["gap16"] = sum(row[k] for k in BANDS)
        result.append(row)
        previous = group
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--kind", choices=("raw", "ema"), default="raw")
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        rows = summarize(archive, args.kind)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
