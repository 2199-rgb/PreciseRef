# Recovering What Matters, Transferring Only What Is Reliable: Toward Precise Reference-Based Super-Resolution

Sihan Ji<sup>1</sup>, Wenxin Chen<sup>2</sup>, Yue Shi<sup>3</sup>, Jiezhang Cao<sup>1,†</sup>

<sup>1</sup>Shanghai Jiao Tong University &nbsp; <sup>2</sup>University of Michigan &nbsp; <sup>3</sup>Shanghai Artificial Intelligence Laboratory <br><sup>†</sup>Corresponding author: caojiezhang@sjtu.edu.cn

[![Project Page](https://img.shields.io/badge/Project-Page-1f6feb.svg)](https://jisihan.org/PreciseRef/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.33455-b31b1b.svg)](https://arxiv.org/abs/2611.33455)
[![VeriRef](https://img.shields.io/badge/Benchmark-VeriRef-green.svg)](https://github.com/2199-rgb/PreciseRef/releases/tag/v1.0)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<p align="center"><img src="assets/teaser.jpg" width="100%"></p>

> 📢 This repository currently releases the **VeriRef benchmark** and the **evaluation code**.
> The PreciseRef **inference code and pretrained weights will be released upon acceptance** of the paper.
>
> 🌐 Project page with interactive comparisons: **https://jisihan.org/PreciseRef/**

## ✨ Highlights

- **Asymmetric Twin-Attention (ATA)**: target and reference tokens share one joint attention, and the reference keeps its own shape, so fine content such as text, codes and identity cues is read directly.
- **Dual-Scale Reference Gating (DRG)**: SRG drops irrelevant global context and BCG suppresses inconsistent local matches, with no extra parameters and no training on wrong references.
- **VeriRef**: 280 text, code and face targets with paired correct and wrong references. PreciseRef reaches 85.6% character accuracy and 76.3% code decoding, against 17.4% and 0% for prior methods.

<p align="center"><img src="assets/pipeline.jpg" width="100%"></p>

## 🔍 1. VeriRef Benchmark

VeriRef tests whether a RefSR method recovers the exact content that only the reference can supply, and whether
it copies content from a wrong reference. Every target has a correct reference and a wrong one.

| Subset | Targets | Metric |
|---|---:|---|
| Text | 100 (467 text regions) | OCR character accuracy |
| Codes | 55 barcodes + 25 QR codes | exact payload decoding |
| Faces | 100 identities | ArcFace similarity to the GT and to the distractor |

Download `benchmarks.tar` from the [release page](https://github.com/2199-rgb/PreciseRef/releases/tag/v1.0) and
extract it in the repository root. It also contains CUFED5 and WR-SR with wrong references.

```
data/VeriRef/{text,barcode,face}/   gt/  lr/  lq_up/  ref/  ref_wrong/  correct.json  wrong.json  ...
data/CUFED5/  data/WR-SR/          Real_Deg/HR  Real_Deg/LR  ref  ref_wrong
```

Each row of `correct.json` / `wrong.json` gives `gt_path`, `lq_path` and `ref_path`. Feed `lq_path` (the LQ input
upsampled to the GT size) and `ref_path` to your method, and save the output as `<id>.png` (the GT filename) in one
folder per condition.

## 📊 2. Evaluation

```bash
pip install -r requirements-eval.txt

python -m evaluation.veriref.score_text  --subset data/VeriRef/text    --pred my_text/ --wrong-pred my_text_wrong/
python -m evaluation.veriref.score_codes --subset data/VeriRef/barcode --pred my_codes/ --wrong-pred my_codes_wrong/
python -m evaluation.veriref.score_faces --subset data/VeriRef/face    --pred my_faces/ --wrong-pred my_faces_wrong/ \
    --arcface-model w600k_r50.onnx
python -m evaluation.iqa --pred my_cufed5/ --gt data/CUFED5/Real_Deg/HR --out my_cufed5_iqa/
```

Face scoring uses the InsightFace `w600k_r50.onnx` ArcFace model (not included). Each script's `--help` lists its options.

## 🖼️ 3. Results

<p align="center"><img src="assets/comparison_veriref.jpg" width="100%"></p>
<p align="center"><img src="assets/comparison_cufed5_wrsr.jpg" width="100%"></p>

## 📜 Citation

```bibtex
@misc{ji2026recoveringmatterstransferringreliable,
  title         = {Recovering What Matters, Transferring Only What Is Reliable: Toward Precise Reference-Based Super-Resolution},
  author        = {Sihan Ji and Wenxin Chen and Yue Shi and Jiezhang Cao},
  year          = {2026},
  eprint        = {2611.33455},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.33455}
}
```

## 📄 License

Code: [MIT](LICENSE). Benchmark images keep the licenses of their sources (see `data/VeriRef/README.md`):
SMVS (text), the ArTe-Lab barcode dataset and the authors' photographs (codes), and FFHQ (faces, CC BY-NC-SA 4.0).
CUFED5 and WR-SR belong to their original authors; the degraded versions are those released with
[Ada-RefSR](https://github.com/vivoCameraResearch/AdaRefSR).
