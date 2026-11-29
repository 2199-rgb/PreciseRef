"""VeriRef text: OCR inside the annotated text boxes and compare with the ground-truth strings.

  python -m evaluation.veriref.score_text --subset data/VeriRef/text \
      --pred outputs/text_correct/eval_pred [--wrong-pred outputs/text_wrong/eval_pred] [--noref outputs/text_noref/eval_pred]

Metrics (each box averaged within its image, then images averaged with equal weight):
  char_acc     1 - CER, clipped to [0, 1]                         ("Text acc." in the paper)
  word_acc     fraction of boxes whose normalized text matches exactly
  region_psnr  PSNR of the rectified box against the GT (auxiliary)
  wrong_copy   wrong-reference outputs: fraction of boxes whose text is within CER 0.3 of a text line of
               the wrong reference, i.e. text copied from the distractor
Boxes carry a difficulty tag (hard / medium / easy); char_acc and word_acc are also reported per tag,
averaged over boxes.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .common import cer, load_manifest, norm_text, path_of, quad_crop
from .ocr import recognize


def load_pred(directory, item_id, shape):
    path = Path(directory) / f"{item_id}.png"
    image = cv2.imread(str(path)) if path.exists() else None
    if image is not None and image.shape[:2] != shape[:2]:
        image = cv2.resize(image, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    return image


def evaluate(manifest, boxes, directory, wrong_lines=None):
    per_item, missing, by_difficulty = {}, 0, {}
    for item_id, item_boxes in boxes["items"].items():
        item = next(x for x in manifest["items"] if x["id"] == item_id)
        gt = cv2.imread(path_of(manifest, item, "gt"))
        image = load_pred(directory, item_id, gt.shape)
        if image is None:
            missing += 1
            continue
        char, word, psnr, copied = [], [], [], []
        for box in item_boxes:
            crop = quad_crop(image, box["gt_quad"])
            text, _ = recognize(crop)
            char.append(1 - min(1.0, cer(text, box["text"])))
            word.append(float(norm_text(text) == norm_text(box["text"])))
            if box.get("diff"):
                by_difficulty.setdefault(box["diff"], []).append((char[-1], word[-1]))
            reference = quad_crop(gt, box["gt_quad"]).astype(np.float64)
            mse = np.mean((crop.astype(np.float64) - reference) ** 2)
            psnr.append(10 * np.log10(255 ** 2 / max(mse, 1e-8)))
            if wrong_lines is not None:
                copied.append(float(any(cer(text, line) <= .3 for line in wrong_lines.get(item_id, [])
                                        if len(norm_text(line)) >= 3)))
        per_item[item_id] = dict(char_acc=float(np.mean(char)), word_acc=float(np.mean(word)),
                                 region_psnr=float(np.mean(psnr)), **({"wrong_copy": float(np.mean(copied))} if copied else {}))
    summary = {k: float(np.mean([v[k] for v in per_item.values()])) for k in next(iter(per_item.values()), {})}
    if by_difficulty:
        summary["by_difficulty"] = {k: dict(n=len(v), char_acc=float(np.mean([x[0] for x in v])),
                                            word_acc=float(np.mean([x[1] for x in v])))
                                    for k, v in sorted(by_difficulty.items())}
    return summary, per_item, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--subset", type=Path, required=True, help="VeriRef text folder (manifest_src.json, boxes.json, ...)")
    parser.add_argument("--pred", type=Path, required=True, help="Predictions with correct references ({id}.png)")
    parser.add_argument("--wrong-pred", type=Path, help="Predictions with wrong references")
    parser.add_argument("--noref", type=Path, help="Predictions without reference (reports the reference gain)")
    parser.add_argument("--out", type=Path, help="JSON output (default: <pred>/veriref_text.json)")
    args = parser.parse_args()

    manifest = load_manifest(args.subset / "manifest_src.json")
    boxes = json.loads((args.subset / "boxes.json").read_text())
    result = dict(n_items=len(boxes["items"]), n_boxes=sum(len(v) for v in boxes["items"].values()))
    summary, per_item, missing = evaluate(manifest, boxes, args.pred)
    result.update(correct=summary, missing=missing, per_item=per_item)
    if args.noref:
        result["no_reference"] = evaluate(manifest, boxes, args.noref)[0]
        result["reference_gain"] = {k: summary[k] - result["no_reference"][k] for k in ("char_acc", "word_acc")}
    if args.wrong_pred:
        wrong_map = json.loads((args.subset / "wrong_map.json").read_text())
        lines = {}
        for item_id, wrong_id in wrong_map.items():
            ocr = args.subset / "ocr" / f"{wrong_id}_ref.json"
            lines[item_id] = [b["text"] for b in json.loads(ocr.read_text())["boxes"]] if ocr.exists() else []
        result["wrong"] = evaluate(manifest, boxes, args.wrong_pred, lines)[0]
    output = args.out or args.pred / "veriref_text.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "per_item"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
