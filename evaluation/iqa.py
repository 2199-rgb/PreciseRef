"""Image-quality metrics on CUFED5 / WR-SR (Tables 2 and 3 of the paper).

  python -m evaluation.iqa --pred outputs/cufed5/eval_pred --gt data/CUFED5/Real_Deg/HR --out outputs/cufed5_iqa

Protocol (as in Ada-RefSR's evaluation): PSNR / SSIM on the Y channel of YCbCr; PSNR, SSIM, LPIPS, NIQE,
MUSIQ and CLIPIQA after cropping 4 pixels from every border; DISTS and FID on the uncropped images.
Predictions and GT are paired by filename stem.
"""
import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image

warnings.filterwarnings("ignore")
FULL_REFERENCE = ("psnr", "ssim", "lpips")
NO_REFERENCE = ("niqe", "musiq", "clipiqa")


def to_tensor(path):
    array = np.asarray(Image.open(path).convert("RGB"), np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)[None]


def crop(tensor, border):
    return tensor if border <= 0 else tensor[..., border:-border, border:-border]


def collect(directory):
    return {p.stem: p for p in sorted(Path(directory).iterdir()) if p.suffix.lower() in (".png", ".jpg", ".jpeg")}


def main():
    parser = argparse.ArgumentParser(description="PSNR / SSIM / LPIPS / DISTS / FID / NIQE / MUSIQ / CLIPIQA")
    parser.add_argument("--pred", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--out", type=Path, required=True, help="Writes metrics.csv and summary.json here")
    parser.add_argument("--border", type=int, default=4)
    parser.add_argument("--no-fid", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import pyiqa
    pred, gt = collect(args.pred), collect(args.gt)
    keys = sorted(set(pred) & set(gt))
    if not keys:
        sys.exit(f"No matching filenames between {args.pred} and {args.gt}")
    if len(keys) < len(gt):
        print(f"[warn] {len(gt) - len(keys)} GT images have no prediction")
    metrics = {name: pyiqa.create_metric(name, device=args.device,
                                         **(dict(test_y_channel=True, color_space="ycbcr") if name in ("psnr", "ssim") else {}))
               for name in FULL_REFERENCE + NO_REFERENCE + ("dists",)}

    rows = []
    for key in keys:
        p, g = to_tensor(pred[key]).to(args.device), to_tensor(gt[key]).to(args.device)
        pc, gc = crop(p, args.border), crop(g, args.border)
        with torch.no_grad():
            row = {"case": key, **{n: float(metrics[n](pc, gc)) for n in FULL_REFERENCE},
                   "dists": float(metrics["dists"](p, g)), **{n: float(metrics[n](pc)) for n in NO_REFERENCE}}
        rows.append(row)
    summary = {name: float(np.mean([r[name] for r in rows])) for name in rows[0] if name != "case"}
    if not args.no_fid:
        summary["fid"] = float(pyiqa.create_metric("fid", device=args.device)(args.pred, args.gt))

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(dict(n=len(keys), **summary), indent=2))
    print(json.dumps(dict(n=len(keys), **{k: round(v, 4) for k, v in summary.items()}), indent=2))


if __name__ == "__main__":
    main()
