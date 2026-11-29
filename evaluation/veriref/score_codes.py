"""VeriRef codes: decode 1D / 2D codes with ZXing and check the exact payload.

  python -m evaluation.veriref.score_codes --subset data/VeriRef/barcode \
      --pred outputs/barcode_correct/eval_pred [--wrong-pred outputs/barcode_wrong/eval_pred]

Metrics:
  decode              fraction of codes decoded to the exact ground-truth payload ("Decode" in the paper)
  decode_by_kind      the same for 1D and 2D codes
  wrong_payload_copy  wrong-reference outputs decoded to the distractor's payload
  wrong_digit_copy    1D codes, wrong reference: the printed digits under the bars (OCR) are closer to the
                      distractor's digits than to the ground truth (similarity >= 0.5 and margin >= 0.2)
"""
import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import zxingcpp

from .common import cer


def digits_near(image, quad):
    from .ocr import detect

    left, top = np.min(quad, axis=0)
    right, bottom = np.max(quad, axis=0)
    width, height = right - left, bottom - top
    crop = image[int(max(0, top - .3 * height)):int(min(image.shape[0], bottom + .6 * height)),
                 int(max(0, left - .15 * width)):int(min(image.shape[1], right + .15 * width))]
    if not crop.size:
        return ""
    boxes = detect(cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
    digits = max((re.sub(r"\D", "", box["text"]) for box in boxes), key=len, default="")
    return digits if len(digits) >= 6 else ""


def score(subset, rows, directory, count_digit_copy):
    total = decoded = copied = digit_total = digit_copied = 0
    by_kind = {kind: [0, 0] for kind in ("1d", "2d")}
    for row in rows:
        prediction = directory / f"{row['id']}.png"
        if not prediction.is_file():
            continue
        image = cv2.imread(str(prediction))
        gt = cv2.imread(str(subset / row["gt"]), cv2.IMREAD_GRAYSCALE)
        if image is None or gt is None:
            raise ValueError(f"Could not read prediction or ground truth for {row['id']}")
        if image.shape[:2] != gt.shape[:2]:
            image = cv2.resize(image, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
        payloads = {code.text.strip() for code in zxingcpp.read_barcodes(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))}
        total += 1
        hit = row["text"] in payloads
        decoded += hit
        copied += row["wrong_text"] in payloads
        by_kind[row["kind"]][0] += hit
        by_kind[row["kind"]][1] += 1
        if count_digit_copy and row["kind"] == "1d":
            digits = digits_near(image, row["code_quad"])
            gt_similarity = 1 - min(1, cer(digits, row["text"]))
            wrong_similarity = 1 - min(1, cer(digits, row["wrong_text"]))
            digit_total += 1
            digit_copied += wrong_similarity >= .5 and wrong_similarity - gt_similarity >= .2
    return dict(n=total, missing=len(rows) - total, decode=decoded / total if total else None,
                decode_by_kind={kind: hits / count if count else None for kind, (hits, count) in by_kind.items()},
                wrong_payload_copy=copied / total if total else None, digit_copy_n=digit_total,
                wrong_digit_copy=digit_copied / digit_total if digit_total else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--subset", type=Path, required=True, help="VeriRef barcode folder (list.json, gt/, ...)")
    parser.add_argument("--pred", type=Path, help="Predictions with correct references ({id}.png)")
    parser.add_argument("--wrong-pred", type=Path, help="Predictions with wrong references")
    parser.add_argument("--decode-only", action="store_true", help="Skip the OCR-based digit-copy measure")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not (args.pred or args.wrong_pred):
        parser.error("Provide --pred or --wrong-pred")
    cv2.setNumThreads(1)
    rows = json.loads((args.subset / "list.json").read_text())
    result = {}
    for condition, directory in (("correct", args.pred), ("wrong", args.wrong_pred)):
        if directory:
            result[condition] = score(args.subset, rows, directory, condition == "wrong" and not args.decode_only)
    output = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
