"""Host-side sanity check for the yolox_soft_v2 compile chain.

Runs the FP32 ONNX and the PTQ-INT8 ONNX over the same images with the exact
preprocessing the on-board C++ node uses (`rcar_yolox::YoloxModel`: letterbox
with TOP-LEFT alignment, pad 114, RGB CHW float32 in [0,255]) and reports, per
image, the detections each model produces plus how well they agree.

The point is to prove the INT8 model is still good BEFORE blaming the board:
if FP32 and INT8 agree here and the board disagrees, the fault is the HyCo
compile, not the quantization.

Usage:
    .venv/bin/python models/yolox_soft/pc_verify.py [-n 12] [-conf 0.3]
"""

import argparse
import os

import numpy as np
import onnxruntime
from PIL import Image

ROOT = "models/yolox_soft"
FP32_ONNX = f"{ROOT}/yolox_m_soft_cut_op13.onnx"
INT8_ONNX = "work_dir/yolox_soft/quant/end2end_patched_quant.onnx"
IMG_DIR = f"{ROOT}/calib200"
CLASS_NAMES = ["carrot", "coke", "egg", "pp_cup", "sponge"]
INPUT_W = INPUT_H = 640
PAD_COLOR = (114, 114, 114)


def letterbox(img_pil):
    """Top-left aligned letterbox, matching BaseModel::software_preprocess with
    get_letterbox_center_align() == false. Returns (NCHW float32, scale)."""
    ow, oh = img_pil.size
    scale = min(INPUT_W / ow, INPUT_H / oh)
    nw, nh = int(ow * scale), int(oh * scale)
    canvas = Image.new("RGB", (INPUT_W, INPUT_H), PAD_COLOR)
    canvas.paste(img_pil.resize((nw, nh), Image.BILINEAR), (0, 0))
    arr = np.asarray(canvas).astype(np.float32).transpose(2, 0, 1)[None, ...]
    return np.ascontiguousarray(arr), scale


def decode_head(out):
    """[1, 10, H, W] -> (boxes_xyxy, scores, class_ids) in letterbox coords.
    Channels are [tx, ty, tw, th, obj, cls0..cls4]; obj/cls are sigmoid'd
    in-graph, so they are read directly (same as yolox_model.cpp)."""
    o = out[0]
    c, h, w = o.shape
    stride = INPUT_W / w
    o = o.reshape(c, h * w)

    tx, ty, tw, th, obj = o[0], o[1], o[2], o[3], o[4]
    cls = o[5:c]

    gy, gx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    gx = gx.reshape(-1).astype(np.float32)
    gy = gy.reshape(-1).astype(np.float32)

    cx = (tx + gx) * stride
    cy = (ty + gy) * stride
    bw = np.exp(np.clip(tw, -10, 10)) * stride
    bh = np.exp(np.clip(th, -10, 10)) * stride

    cls_id = np.argmax(cls, axis=0)
    score = obj * cls[cls_id, np.arange(cls.shape[1])]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    return boxes, score, cls_id


def nms(boxes, scores, iou_thr):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


def detect(sess, img_pil, conf_thr, nms_thr):
    blob, scale = letterbox(img_pil)
    outs = sess.run(None, {sess.get_inputs()[0].name: blob})
    # Heads come back in whatever order the graph declares; sort by grid size
    # (80 -> 40 -> 20) so both models are decoded identically.
    outs = sorted(outs, key=lambda o: -o.shape[-1])

    boxes, scores, classes = [], [], []
    for o in outs:
        b, s, c = decode_head(o)
        boxes.append(b)
        scores.append(s)
        classes.append(c)
    boxes = np.concatenate(boxes, 0)
    scores = np.concatenate(scores, 0)
    classes = np.concatenate(classes, 0)

    m = scores >= conf_thr
    boxes, scores, classes = boxes[m], scores[m], classes[m]
    boxes /= scale  # top-left letterbox -> original image coords

    dets = []
    for cid in np.unique(classes):
        idx = np.where(classes == cid)[0]
        for k in nms(boxes[idx], scores[idx], nms_thr):
            j = idx[k]
            dets.append((boxes[j], float(scores[j]), int(cid)))
    dets.sort(key=lambda d: -d[1])
    return dets, outs


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ar = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (ar + 1e-9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-n", "--num", type=int, default=12)
    p.add_argument("-conf", type=float, default=0.3)
    p.add_argument("-nms", type=float, default=0.45)
    p.add_argument("--fp32", default=FP32_ONNX)
    p.add_argument("--int8", default=INT8_ONNX)
    args = p.parse_args()

    so = onnxruntime.SessionOptions()
    so.log_severity_level = 3
    fp32 = onnxruntime.InferenceSession(args.fp32, so, providers=["CPUExecutionProvider"])
    int8 = onnxruntime.InferenceSession(args.int8, so, providers=["CPUExecutionProvider"])

    names = sorted(os.listdir(IMG_DIR))[: args.num]
    n_f = n_i = n_match = 0
    for name in names:
        img = Image.open(os.path.join(IMG_DIR, name)).convert("RGB")
        df, _ = detect(fp32, img, args.conf, args.nms)
        di, _ = detect(int8, img, args.conf, args.nms)
        n_f += len(df)
        n_i += len(di)

        matched = 0
        used = set()
        for bf, sf, cf in df:
            for k, (bi, si, ci) in enumerate(di):
                if k in used or ci != cf:
                    continue
                if iou(bf, bi) >= 0.5:
                    used.add(k)
                    matched += 1
                    break
        n_match += matched

        def fmt(d):
            return ", ".join(f"{CLASS_NAMES[c]}:{s:.2f}" for _, s, c in d[:4]) or "-"

        print(f"{name[:44]:44s} fp32[{len(df)}] {fmt(df):38s} | int8[{len(di)}] {fmt(di)}")

    print(f"\nFP32 dets={n_f}  INT8 dets={n_i}  matched(IoU>=0.5, same class)={n_match}")
    if n_f:
        print(f"recall of FP32 dets by INT8: {100.0 * n_match / n_f:.1f}%")


if __name__ == "__main__":
    main()
