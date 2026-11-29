"""Shared helpers for VeriRef scoring: manifests, perspective crops, text normalization and CER."""
import json
import re
import unicodedata
from pathlib import Path

import cv2
import numpy as np


def load_manifest(path):
    """Text manifest: {"root": ..., "items": [{"id", "gt", "ref", ...}]}; paths are relative to root."""
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    manifest["root"] = str(path.parent / (manifest.get("root") or "."))
    return manifest


def path_of(manifest, item, key):
    value = item.get(key)
    return None if value is None else str(Path(manifest["root"]) / value)


def quad_crop(image, quad, out_h=None):
    """Rectify a quadrilateral (top-left, top-right, bottom-right, bottom-left) into an upright rectangle."""
    q = np.float32(quad)
    w = int(round(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))))
    h = int(round(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))))
    if out_h:
        w, h = max(1, int(w * out_h / max(h, 1))), out_h
    w, h = max(w, 2), max(h, 2)
    matrix = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]))
    return cv2.warpPerspective(image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def norm_text(s, keep_case=False):
    """NFKC, no whitespace, unified dashes and dots; case-insensitive by default."""
    s = unicodedata.normalize("NFKC", s or "")
    s = re.sub(r"\s+", "", s)
    s = s.replace("—", "-").replace("–", "-").replace("·", ".")
    return s if keep_case else s.lower()


def edit_distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred, ref):
    """Character error rate after normalization. An empty reference gives 0 (empty prediction) or 1."""
    p, r = norm_text(pred), norm_text(ref)
    if not r:
        return 0.0 if not p else 1.0
    return edit_distance(p, r) / len(r)
