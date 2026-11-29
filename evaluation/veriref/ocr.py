"""OCR with RapidOCR (ONNX export of the PaddleOCR models; runs on CPU)."""
import cv2

_ENGINE = None


def engine():
    global _ENGINE
    if _ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR
        _ENGINE = RapidOCR()
    return _ENGINE


def detect(image_bgr):
    """Detection + recognition on a full image -> [{"quad", "text", "conf"}]."""
    result, _ = engine()(image_bgr)
    return [dict(quad=[[float(x), float(y)] for x, y in box], text=text, conf=float(conf))
            for box, text, conf in result or []]


def recognize(crop_bgr, min_h=48):
    """Recognition only, on an already rectified text region. Short crops are enlarged to min_h."""
    if crop_bgr is None or crop_bgr.size == 0:
        return "", 0.0
    h = crop_bgr.shape[0]
    if h < min_h:
        k = min_h / h
        crop_bgr = cv2.resize(crop_bgr, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    crop_bgr = cv2.copyMakeBorder(crop_bgr, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
    try:
        result, _ = engine()(crop_bgr, use_det=False, use_cls=False, use_rec=True)
    except TypeError:                       # older RapidOCR without these switches: detect, then join left to right
        boxes = detect(crop_bgr)
        return ("".join(b["text"] for b in sorted(boxes, key=lambda b: b["quad"][0][0])),
                min((b["conf"] for b in boxes), default=0.0))
    if not result:
        return "", 0.0
    top = result[0]
    return (top[0], float(top[1])) if isinstance(top, (list, tuple)) and len(top) >= 2 else (str(top), 0.0)
