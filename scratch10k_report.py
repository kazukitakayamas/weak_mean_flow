"""Render host-visible reports with Pillow (already required by torchvision)."""
import csv
import fcntl
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ARMS = ("weak_only", "hybrid")
COLORS = {"weak_only": "#53657a", "hybrid": "#007e79"}


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def write_png(image, path):
    tmp = path.with_suffix(".tmp")
    image.save(tmp, format="PNG")
    tmp.replace(path)


def curves(path, panels):
    img = Image.new("RGB", (860, 280 * len(panels)), "white")
    pen = ImageDraw.Draw(img)
    for i, (title, series) in enumerate(panels):
        top = i * 280
        pen.text((78, top+6), title, fill="#252b31", font=font(17))
        for j, arm in enumerate(series):
            x = 600 + j*115
            pen.line((x, top+18, x+16, top+18), fill=COLORS[arm], width=3)
            pen.text((x+20, top+8), arm, fill=COLORS[arm], font=font(14))
        points = [p for items in series.values() for p in items]
        if not points:
            continue
        ymin, ymax = min(y for x,y in points), max(y for x,y in points)
        pad = max((ymax-ymin)*0.08, abs(ymax)*0.005, 1e-8)
        ymin, ymax = ymin-pad, ymax+pad
        x0, x1, y0, y1 = 80, 820, top+43, top+233
        def xy(x, y):
            return (x0 + (x1-x0)*x/10000, y1 - (y1-y0)*(y-ymin)/(ymax-ymin))
        for frac in (0, .25, .5, .75, 1):
            y = ymin+frac*(ymax-ymin)
            _, yy = xy(0,y)
            pen.line((x0, yy, x1, yy), fill="#e1e4e8")
            pen.text((4, yy-7), f"{y:.4g}", fill="#42505b", font=font(13))
        for x in (0, 2000, 4000, 6000, 8000, 10000):
            xx,_ = xy(x, ymin)
            pen.text((xx-12, y1+5), str(x), fill="#42505b", font=font(13))
        pen.text((405,y1+22), "Training step", fill="#42505b", font=font(13))
        for arm, data in series.items():
            pts = [xy(x,y) for x,y in data]
            if len(pts) > 1:
                pen.line(pts, fill=COLORS[arm], width=2)
            if len(pts) <= 10:
                for x,y in pts:
                    pen.ellipse((x-3,y-3,x+3,y+3), fill=COLORS[arm])
    write_png(img, path)


def sample_grid(out, step):
    sheet = Image.new("RGB", (570, 610), "white")
    d = ImageDraw.Draw(sheet)
    nearest = getattr(Image, "Resampling", Image).NEAREST
    for i, arm in enumerate(ARMS):
        for j, n in enumerate((1, 16)):
            dest = out / arm / "layer2/eval" / f"step_{step:06d}"
            with Image.open(dest / f"ema_{n}nfe.png") as pic:
                x, y = 8 + 280*j, 6 + 302*i
                d.text((x, y), f"{arm}   {n} NFE   step {step}", fill=COLORS[arm], font=font(16))
                sheet.paste(pic.convert("RGB").resize((268,268), nearest), (x, y+25))
    write_png(sheet, out / f"samples_{step:06d}.png")


def refresh_report(out):
    out = Path(out)
    with (out / "report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        scores, paired, histories = {}, {}, {}
        for arm in ARMS:
            folder = out / arm / "layer2"
            histories[arm] = read_rows(folder/"training.csv") if (folder/"training.csv").exists() else []
            # paired.csv is committed after all image and FID outputs for this arm/step.
            for p in sorted(folder.glob("eval/step_*/paired.csv")):
                row, = read_rows(p)
                step = int(row["step"])
                paired[step,arm] = row
                for f in read_rows(p.with_name("fid.csv")):
                    if f["weight"] == "ema":
                        scores[step,int(f["nfe"]),arm] = float(f["FID"])
        rows = []
        for step,n in sorted({(s,n) for s,n,a in scores}):
            if all((step,n,a) in scores for a in ARMS):
                w,h = (scores[step,n,a] for a in ARMS)
                rows.append(dict(step=step,nfe=n,weak_only=w,hybrid=h,hybrid_minus_weak_only=h-w))
        if rows:
            write_csv(out/"comparison.csv", list(rows[0]), rows)
            curves(out/"fid.png", [(f"EMA FID   |   {n} NFE", {
                a:[(r["step"],r[a]) for r in rows if r["nfe"] == n] for a in ARMS})
                for n in (1,16)])
            steps = sorted({r["step"] for r in rows})
            for s in steps:
                if not (out / f"samples_{s:06d}.png").exists():
                    sample_grid(out,s)
            curves(out/"paired.png", [(key + " vs frozen 7k / 16 NFE", {
                a:[(s,float(paired[s,a][key])) for s in steps] for a in ARMS})
                for key in ("pixel_mse","layer2_mse")])
        panels = []
        for key in ("diag_mse", "drift_loss", "drift_grad_ratio"):
            series = {}
            for a,history in histories.items():
                obs = [(int(r["step"]),float(r[key])) for r in history
                       if r.get(key) and math.isfinite(float(r[key]))]
                if len(obs) >= 25:
                    x,y = zip(*obs)
                    series[a] = list(zip(x[24:],np.convolve(y,np.ones(25)/25,"valid")))
            panels.append((key+"   |   25-step moving average",series))
        if any(histories.values()):
            curves(out/"training.png",panels)
