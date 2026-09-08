#!/usr/bin/env python3
"""Board mAP@0.5 over TVM RPC, feeding the int8 input itself.

Use this INSTEAD of REACTION's `action: eval`, which reports mAP 0.00 for this build,
docs/KNOWN_ISSUES.md section 2. It re-applies the QuantizeLinear that `remove_input_quantize: true`
stripped (params read straight out of the quantized ONNX) and reuses this package's own
letterbox / postprocess / compute_map, so the number is directly comparable to eval_host.py.

    python3 scripts/eval_board.py --artifact models/model_chess.so \
        --quant-onnx end2end_patched_quant.onnx --host <board-ip>
"""
import argparse
import os
import sys

import onnx
import tvm
from onnx import numpy_helper
from PIL import Image
from tvm import rpc
from tvm.contrib import graph_executor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CFG, INPUT_NAME, NC, compute_map, letterbox,  # noqa: E402
                    load_image_label_pairs, parse_yolo_label, postprocess, print_metric_table,
                    quantize_input, resolve_dir)


def read_input_quant(quant_onnx, input_name):
    """The scale/zero the compile stripped out of the graph. Never hardcode these."""
    m = onnx.load(quant_onnx, load_external_data=False)
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    for n in m.graph.node:
        if n.op_type == "QuantizeLinear" and n.input[0] == input_name:
            return float(init[n.input[1]]), int(init[n.input[2]])
    sys.exit(f"no QuantizeLinear on input {input_name!r} in {quant_onnx}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--artifact", required=True, help="compiled .so or .tar to upload")
    p.add_argument("--quant-onnx", required=True)
    p.add_argument("--host", default=os.environ.get("BOARD_IP"), required=not os.environ.get("BOARD_IP"),
                   help="board address (default: $BOARD_IP)")
    p.add_argument("--port", type=int, default=9090)
    p.add_argument("--input-name", default=INPUT_NAME,
                   help="graph input to feed. Never select it by index, see KNOWN_ISSUES section 1")
    p.add_argument("--input", default=None, help="validation dir ($VALID_DIR, else model.yaml)")
    p.add_argument("-ss", "--subset", type=int, default=10**9)
    p.add_argument("-conf", type=float, default=0.25)
    p.add_argument("-nms", type=float, default=0.45)
    p.add_argument("-iou", type=float, default=0.5)
    a = p.parse_args()

    scale, zp = read_input_quant(a.quant_onnx, a.input_name)
    print(f"input quant: scale={scale!r} zero_point={zp}")

    data_dir = a.input or resolve_dir("VALID_DIR", "validation")
    pairs = load_image_label_pairs(data_dir, a.subset)
    print(f"loaded {len(pairs)} labeled images from {data_dir}")

    remote = rpc.connect(a.host, a.port)
    remote.upload(a.artifact)
    gm = graph_executor.GraphModule(
        remote.load_module(os.path.basename(a.artifact))["default"](remote.cpu(0)))
    dev = remote.cpu(0)
    print(f"module loaded on {a.host}:{a.port}, feeding input {a.input_name!r}")

    all_preds = {c: [] for c in range(NC)}
    all_gts = {c: {} for c in range(NC)}
    ndet = 0
    for idx, (ip, lp) in enumerate(pairs):
        img = Image.open(ip).convert("RGB")
        blob, sc, px, py = letterbox(img)
        gm.set_input(a.input_name, tvm.nd.array(quantize_input(blob, scale, zp), dev))
        gm.run()
        outs = [gm.get_output(i).numpy() for i in range(gm.get_num_outputs())]
        dets = postprocess(outs, sc, px, py, a.conf, a.nms)
        ndet += len(dets)
        for b, s, c in dets:
            all_preds[c].append((s, idx, b))
        gb, gc = parse_yolo_label(lp, img.width, img.height)
        for b, c in zip(gb, gc):
            if 0 <= c < NC:
                all_gts[c].setdefault(idx, []).append(b)
        if (idx + 1) % 25 == 0:
            print(f"  {idx + 1}/{len(pairs)} dets={ndet}")

    mAP, per_class = compute_map(all_preds, all_gts, a.iou)
    print_metric_table(f"BOARD {a.host}  (conf={a.conf}, IoU={a.iou})", mAP, per_class,
                       f"mAP@{a.iou}")
    print(f"  dets={ndet}")
    print("\nFor latency use REACTION `action: latency`, time_evaluator over RPC is unreliable\n"
          "(host and board TVM disagree on runtime.RPCTimeEvaluator's arity).")


if __name__ == "__main__":
    main()
