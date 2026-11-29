"""VeriRef faces: ArcFace cosine similarity of the restored face to the ground truth and to the distractor.

  python -m evaluation.veriref.score_faces --subset data/VeriRef/face --arcface-model w600k_r50.onnx \
      --pred outputs/face_correct/eval_pred [--wrong-pred outputs/face_wrong/eval_pred]

Metrics: correct.id = "ID"; wrong.id = "ID_wrong" (similarity to the GT under a wrong reference);
wrong.id_leak = "ID leak_wrong" (similarity to the identity of the wrong reference).
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--subset", type=Path, required=True, help="VeriRef face folder (list.json, gt/, ...)")
    parser.add_argument("--arcface-model", type=Path, required=True, help="InsightFace w600k_r50.onnx")
    parser.add_argument("--pred", type=Path, help="Predictions with correct references ({id}.png)")
    parser.add_argument("--wrong-pred", type=Path, help="Predictions with wrong references")
    parser.add_argument("--sanity", action="store_true", help="Check that GT-reference pairs beat GT-distractor pairs")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not (args.pred or args.wrong_pred or args.sanity):
        parser.error("Provide --pred, --wrong-pred, or --sanity")

    rows = json.loads((args.subset / "list.json").read_text())
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(args.arcface_model), options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    @lru_cache(maxsize=None)
    def embed(path):
        with Image.open(path) as image:
            width, height = image.size
            crop = image.convert("RGB").crop((.1 * width, .15 * height, .9 * width, .95 * height))
            pixels = np.asarray(crop.resize((112, 112), Image.Resampling.BICUBIC), dtype=np.float32)
        embedding = session.run(None, {input_name: ((pixels - 127.5) / 127.5).transpose(2, 0, 1)[None]})[0][0]
        return embedding / np.linalg.norm(embedding)

    result = {}
    if args.sanity:
        same = np.array([embed(args.subset / r["gt"]) @ embed(args.subset / r["ref"]) for r in rows])
        different = np.array([embed(args.subset / r["gt"]) @ embed(args.subset / r["ref_wrong"]) for r in rows])
        result["sanity"] = dict(n=len(rows), same_mean=float(same.mean()), different_mean=float(different.mean()),
                                pair_accuracy=float((same > different).mean()))
    for condition, directory in (("correct", args.pred), ("wrong", args.wrong_pred)):
        if not directory:
            continue
        to_gt, to_distractor = [], []
        for row in rows:
            prediction = directory / f"{row['id']}.png"
            if prediction.is_file():
                embedding = embed(prediction)
                to_gt.append(float(embedding @ embed(args.subset / row["gt"])))
                to_distractor.append(float(embedding @ embed(args.subset / row["ref_wrong"])))
        result[condition] = dict(n=len(to_gt), missing=len(rows) - len(to_gt),
                                 id=float(np.mean(to_gt)) if to_gt else None,
                                 id_leak=float(np.mean(to_distractor)) if to_distractor else None)
    output = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
