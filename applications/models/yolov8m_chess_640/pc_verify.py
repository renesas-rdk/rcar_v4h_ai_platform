"""PC-side bounding-box verification for the chess YOLOv8 model.

Runs the FP32 (best.onnx / single-head 16-ch) and INT8 (end2end_patched_quant.onnx /
2-head boxes+scores) models on a real chess image, does full decode + per-class NMS,
draws boxes, and saves annotated images. This proves the ONNX pipeline produces correct
bounding boxes on the PC *before* anything is tried on the board.

Usage:
  .venv/bin/python models/yolov8m_chess_640/pc_verify.py \
      --img models/yolov8m_chess_640/valid/images/<name>.jpg \
      --fp32 models/yolov8m_chess_640/yolov8m_chess_640.onnx \
      --int8 models/yolov8m_chess_640/end2end_patched_quant.onnx
"""
import argparse
import os
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

CLASS_NAMES = ["black-bishop", "black-king", "black-knight", "black-pawn", "black-queen",
               "black-rook", "white-bishop", "white-king", "white-knight", "white-pawn",
               "white-queen", "white-rook"]
NC = len(CLASS_NAMES)
COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48),
          (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60),
          (250, 190, 190), (0, 128, 128), (170, 110, 40), (128, 0, 0)]
S = 640
PAD = (114, 114, 114)


def letterbox(img):
    ow, oh = img.size
    scale = min(S / ow, S / oh)
    nw, nh = int(ow * scale), int(oh * scale)
    resized = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (S, S), PAD)
    px, py = (S - nw) // 2, (S - nh) // 2
    canvas.paste(resized, (px, py))
    arr = np.asarray(canvas).astype(np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)[None]
    return np.ascontiguousarray(arr), scale, px, py


def nms(boxes, scores, thr=0.45):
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
        order = order[1:][iou <= thr]
    return keep


def decode(merged, scale, px, py, conf=0.25, nms_thr=0.45):
    """merged: [16, 21504] -> list of (xyxy_orig, score, cid)."""
    pred = merged.T  # [21504, 16]
    boxes = pred[:, :4]
    scores = pred[:, 4:]
    cids = np.argmax(scores, axis=1)
    confs = scores[np.arange(len(scores)), cids]
    m = confs > conf
    boxes, confs, cids = boxes[m], confs[m], cids[m]
    if len(boxes) == 0:
        return []
    x1 = (boxes[:, 0] - boxes[:, 2] / 2 - px) / scale
    y1 = (boxes[:, 1] - boxes[:, 3] / 2 - py) / scale
    x2 = (boxes[:, 0] + boxes[:, 2] / 2 - px) / scale
    y2 = (boxes[:, 1] + boxes[:, 3] / 2 - py) / scale
    xyxy = np.stack([x1, y1, x2, y2], axis=1)
    dets = []
    for c in range(NC):
        cm = cids == c
        if not np.any(cm):
            continue
        keep = nms(xyxy[cm], confs[cm], nms_thr)
        cb, cs = xyxy[cm], confs[cm]
        for k in keep:
            dets.append((cb[k], float(cs[k]), c))
    return dets


def run_model(path, blob):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    outs = sess.run(None, {iname: blob})
    onames = [o.name for o in sess.get_outputs()]
    if len(outs) == 1:                       # single-head [1,16,21504]
        merged = outs[0][0]
    else:                                    # 2-head: find 4-ch boxes + 12-ch scores
        by_ch = {o.shape[1]: o[0] for o in outs}
        merged = np.concatenate([by_ch[4], by_ch[NC]], axis=0)  # [16,21504]
    return merged, onames


def draw(img, dets, out_path):
    out = img.copy().convert("RGB")
    d = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=18)
    for box, score, cid in dets:
        x1, y1, x2, y2 = [float(v) for v in box]
        d.rectangle([x1, y1, x2, y2], outline=COLORS[cid], width=3)
        d.text((x1, max(0, y1 - 20)), f"{CLASS_NAMES[cid]} {score:.2f}", fill=COLORS[cid], font=font)
    out.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--fp32", default="models/yolov8m_chess_640/yolov8m_chess_640.onnx")
    ap.add_argument("--int8", default="models/yolov8m_chess_640/end2end_patched_quant.onnx")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--outdir", default="models/yolov8m_chess_640/output_verify")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    img = Image.open(args.img).convert("RGB")
    blob, scale, px, py = letterbox(img)
    stem = os.path.splitext(os.path.basename(args.img))[0]
    print(f"image {args.img}  size={img.size}  letterbox scale={scale:.4f} pad=({px},{py})")

    for tag, path in [("fp32", args.fp32), ("int8", args.int8)]:
        merged, onames = run_model(path, blob)
        sc = merged[4:]
        dets = decode(merged, scale, px, py, conf=args.conf)
        top = sorted(dets, key=lambda x: -x[1])[:5]
        print(f"\n[{tag}] {path}")
        print(f"  outputs={onames}  class-score[min,max]=[{sc.min():.4f},{sc.max():.4f}]  "
              f"#anchors>0.5={(sc.max(0) > 0.5).sum()}")
        print(f"  detections after NMS (conf>{args.conf}): {len(dets)}")
        for box, s, c in top:
            print(f"    {CLASS_NAMES[c]:14s} {s:.3f}  xyxy=({box[0]:.0f},{box[1]:.0f},{box[2]:.0f},{box[3]:.0f})")
        outp = os.path.join(args.outdir, f"{stem}_{tag}.jpg")
        draw(img, dets, outp)
        print(f"  saved -> {outp}")


if __name__ == "__main__":
    main()
