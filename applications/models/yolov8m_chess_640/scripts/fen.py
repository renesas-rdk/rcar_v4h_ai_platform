"""Static-image FEN pipeline: run the INT8 model (host == board) -> detect -> squares -> FEN.

Board geometry is a homography from the 4 corners of the 8x8 playing area onto a canonical
800x800 board (a8 = top-left, h1 = bottom-right). Each detection's bbox base is mapped to a
square by weighted multi-probe voting, then the FEN piece-placement field is assembled
(ports of the rzv map_detection_to_square / generate_fen_string). A grid overlay is drawn on
the output so the corners can be verified and refined.
"""
import argparse
import os
import sys
import numpy as np
import cv2
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PKG_DIR  # noqa: E402

CLASS_NAMES = ["black-bishop", "black-king", "black-knight", "black-pawn", "black-queen",
               "black-rook", "white-bishop", "white-king", "white-knight", "white-pawn",
               "white-queen", "white-rook"]
NC = len(CLASS_NAMES)
PIECE_MAP = {"white-king": "K", "white-queen": "Q", "white-rook": "R", "white-bishop": "B",
             "white-knight": "N", "white-pawn": "P", "black-king": "k", "black-queen": "q",
             "black-rook": "r", "black-bishop": "b", "black-knight": "n", "black-pawn": "p"}
S = 640
BOARD_PX = 800.0
SQ = BOARD_PX / 8.0

# 4 corners of the 8x8 PLAYING AREA in the image, order: a8(TL), h8(TR), h1(BR), a1(BL).
DEFAULT_CORNERS = [(600, 165), (1505, 120), (1470, 1015), (490, 1015)]


def letterbox(img, pad=114):
    h, w = img.shape[:2]
    sc = min(S / w, S / h)
    nw, nh = int(w * sc), int(h * sc)
    canvas = np.full((S, S, 3), pad, np.uint8)
    px, py = (S - nw) // 2, (S - nh) // 2
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(blob.transpose(2, 0, 1)[None]), sc, px, py


def nms(boxes, scores, thr=0.45):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= thr]
    return keep


def detect(onnx, img, conf=0.5):
    blob, sc, px, py = letterbox(img)
    sess = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
    outs = sess.run(None, {sess.get_inputs()[0].name: blob})
    if len(outs) == 1:     # single-head [1,4+nc,G]
        merged = outs[0][0]
        box, cls = merged[:4].T, merged[4:].T
    else:
        by = {o.shape[1]: o[0] for o in outs}
        box = by[4].T          # [G,4]
        cls = by[NC].T         # [G,nc]
    cids = cls.argmax(1); confs = cls[np.arange(len(cls)), cids]
    m = confs > conf
    box, confs, cids = box[m], confs[m], cids[m]
    x1 = (box[:, 0] - box[:, 2] / 2 - px) / sc; y1 = (box[:, 1] - box[:, 3] / 2 - py) / sc
    x2 = (box[:, 0] + box[:, 2] / 2 - px) / sc; y2 = (box[:, 1] + box[:, 3] / 2 - py) / sc
    xyxy = np.stack([x1, y1, x2, y2], 1)
    dets = []
    for c in range(NC):
        cm = cids == c
        if not cm.any():
            continue
        keep = nms(xyxy[cm], confs[cm])
        cb, cs = xyxy[cm], confs[cm]
        for k in keep:
            dets.append((cb[k], float(cs[k]), c))
    return dets


def map_to_square(bbox_xyxy, H_img2board):
    """Port of rzv map_detection_to_square: probe points near bbox base, weighted vote."""
    x1, y1, x2, y2 = bbox_xyxy
    cx = (x1 + x2) / 2.0; bw = x2 - x1; bh = y2 - y1
    probes, weights = [], []
    for fy, wy in [(0.85, 1), (0.90, 2), (0.95, 3)]:
        py = y1 + bh * fy
        for dx, wx in [(-0.1, 2), (0.0, 3), (0.1, 2)]:
            probes.append([cx + bw * dx, py]); weights.append(wy * wx)
    pts = np.array(probes, np.float32).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(pts, H_img2board).reshape(-1, 2)
    votes = {}
    total_w = 0.0
    for (bx, by), w in zip(out, weights):
        total_w += w
        if 0 <= bx < BOARD_PX and 0 <= by < BOARD_PX:
            f = int(bx / SQ); rank_from_top = int(by / SQ)
            idx = (7 - rank_from_top) * 8 + f     # a1=0 .. h8=63
            votes[idx] = votes.get(idx, 0) + w
    if not votes:
        return -1
    best = max(votes, key=votes.get)
    if votes[best] < 0.3 * total_w or votes[best] < 1.0:
        return -1
    return best


def fen(board):
    rows = []
    for rank in range(7, -1, -1):
        row = ""; empty = 0
        for f in range(8):
            p = board[rank * 8 + f]
            if p == ".":
                empty += 1
            else:
                if empty:
                    row += str(empty); empty = 0
                row += p
        if empty:
            row += str(empty)
        rows.append(row)
    return "/".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--onnx", default=os.path.join(PKG_DIR, "end2end_patched_quant.onnx"))
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--corners", default=None, help="8 ints: a8x,a8y,h8x,h8y,h1x,h1y,a1x,a1y")
    ap.add_argument("--out", default="output_verify/static_fen.jpg")
    args = ap.parse_args()

    img = cv2.imread(args.img)
    corners = DEFAULT_CORNERS if not args.corners else \
        [(int(v.split(',')[0]), int(v.split(',')[1])) for v in
         [args.corners.replace(' ', '').split(';')][0]] if ';' in args.corners else \
        list(zip(*[iter([int(x) for x in args.corners.split(',')])] * 2))
    img_corners = np.array(corners, np.float32)
    board_corners = np.array([[0, 0], [BOARD_PX, 0], [BOARD_PX, BOARD_PX], [0, BOARD_PX]], np.float32)
    H_board2img = cv2.getPerspectiveTransform(board_corners, img_corners)
    H_img2board = cv2.getPerspectiveTransform(img_corners, board_corners)

    dets = detect(args.onnx, img, args.conf)
    print(f"{len(dets)} detections")

    board = ["."] * 64
    conf_at = {}
    vis = img.copy()
    # grid overlay
    for i in range(9):
        p1 = cv2.perspectiveTransform(np.array([[[i * SQ, 0]]], np.float32), H_board2img)[0, 0]
        p2 = cv2.perspectiveTransform(np.array([[[i * SQ, BOARD_PX]]], np.float32), H_board2img)[0, 0]
        cv2.line(vis, tuple(p1.astype(int)), tuple(p2.astype(int)), (0, 255, 255), 1)
        p3 = cv2.perspectiveTransform(np.array([[[0, i * SQ]]], np.float32), H_board2img)[0, 0]
        p4 = cv2.perspectiveTransform(np.array([[[BOARD_PX, i * SQ]]], np.float32), H_board2img)[0, 0]
        cv2.line(vis, tuple(p3.astype(int)), tuple(p4.astype(int)), (0, 255, 255), 1)

    for bbox, score, cid in dets:
        sq = map_to_square(bbox, H_img2board)
        name = CLASS_NAMES[cid]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        base = (int((x1 + x2) / 2), int(y2))
        cv2.circle(vis, base, 5, (255, 0, 255), -1)
        if sq >= 0 and (sq not in conf_at or score > conf_at[sq]):
            board[sq] = PIECE_MAP[name]; conf_at[sq] = score
        sqname = "??" if sq < 0 else "abcdefgh"[sq % 8] + str(sq // 8 + 1)
        cv2.putText(vis, f"{PIECE_MAP[name]}:{sqname}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    f = fen(board)
    print("FEN:", f)
    print("mapped", sum(1 for c in board if c != "."), "of", len(dets), "detections to squares")
    # ascii board
    for rank in range(7, -1, -1):
        print(rank + 1, " ".join(board[rank * 8 + fi] for fi in range(8)))
    print("  a b c d e f g h")
    cv2.imwrite(args.out, vis)
    print("saved", args.out)


if __name__ == "__main__":
    main()
