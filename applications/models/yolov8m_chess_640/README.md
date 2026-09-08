# yolov8m_chess_640

A YOLOv8m chess-piece detector for R-Car V4H2. It classifies 12 chess-piece classes at 640x640
resolution, and it includes an image to detection to Forsyth-Edwards Notation (FEN) board-state
pipeline.

For layout and conventions, see [PACKAGE_LAYOUT.md](../../docs/PACKAGE_LAYOUT.md). For
machine-readable facts, see [model.yaml](model.yaml). Where this README and `model.yaml`
disagree, `model.yaml` is correct.

## 1. Specification

Table 1 describes the model interface.

Table 1. Model interface

| Property | Value |
| --- | --- |
| Input | `images`, shape `[1,3,640,640]`, RGB CHW float32 in the range `[0, 1]`, divided by 255, no mean or standard deviation |
| Preprocessing | Letterbox to 640x640, pad color `(114,114,114)`, centered |
| Output | `output0`, shape `[1,16,8400]`. Channels 0 to 3 hold `cx,cy,w,h` in 640-pixel space. Channels 4 to 15 hold per-class scores. |
| Decoding | The graph applies sigmoid internally. Reverse the letterbox, then apply per-class Non-Maximum Suppression (NMS). |
| Backend | `tvm_cch`. The Convolutional Neural Network Intellectual Property (CNNIP) block runs the convolutions and one Arm A76 thread runs the Distribution Focal Loss (DFL) decode tail. No CEVA-SDT license is required, and the Digital Signal Processor (DSP) stays free. |
| Classes | Identifiers 0 to 11, in alphabetical order: `black-bishop`, `black-king`, `black-knight`, `black-pawn`, `black-queen`, `black-rook`, then the six `white-` equivalents |

## 2. Results

Table 2 gives the accuracy and latency measured on a V4H2 Sparrow Hawk board
running Ubuntu 24.04, over the 93-image validation set at a confidence threshold
of 0.25.

Table 2. Measured accuracy and board latency

| Configuration | mAP@0.5 | Board inference |
| --- | --- | --- |
| Host FP32 (`yolov8m_chess_640.onnx`) | 96.05% | - |
| Host INT8 (`end2end_patched_quant.onnx`) | 95.63% | - |
| Board `tvm_cch` (`models/model_chess.so`) | 95.53% | 21.34 ms, approximately 47 fps |

Quantization and compilation cost 0.52 percentage points of mAP. At n=100 the per-core split of
the 21.34 ms total is 10.76 ms on the CNNIP, 10.58 ms on the CPU, and 0.00 ms on the DSP.

The board, the host INT8 model, and the host FP32 model all produce the same FEN string for
`test_data/chess_pieces.png`, with 32 of 32 pieces mapped:
`3BN3/P2P2PP/R1b1PN2/1P1pkPrB/P1K2pnp/2rp2q1/ppp2nRp/2Q1b3`.

The validation set is held out from the 200-image calibration set, so this is a generalization
estimate. In `yolov8n_rps_full` the two sets coincide, and its numbers are not comparable in that
respect.

Verified paths: the `latency` action, `scripts/eval_host.py`, `scripts/eval_board.py`, and the
Robot Operating System 2 (ROS2) node. Not verified: the `app` action.

The metric is 101-point interpolated Average Precision (AP), implemented in
`scripts/common.py::ap_101`. A different interpolation produces a different value from the same
detections.

## 3. Package layout

```
yolov8m_chess_640/
|-- README.md, model.yaml
|-- reaction.yaml                    compile and app recipe, task tvm_cch
|-- exec_config.json                 app execution graph, carries "input_name": "images"
|-- CMakeLists.txt                   declares model(model_chess)
|-- prepostproc.cc                   board-side letterbox, 16-channel decode, NMS, and drawing
|-- preprocess.py                    INT8 calibration reader, 640, gray-114 letterbox, 200 images
|-- app_models_requirements.txt      application CSV row
|-- byom_requirements.txt            BYOM CSV row
|-- scripts/
|   |-- common.py                    letterbox, decode, NMS, and 101-point AP
|   |-- eval_host.py                 host mAP@0.5 for any chess ONNX file
|   |-- eval_board.py                board mAP over TVM RPC, applies the input quantization
|   |-- verify_graph.py              print the compiled graph's real inputs
|   |-- demo.py                      draw boxes from an ONNX file
|   |-- fen.py                       detections to 8x8 square mapping to FEN
|   `-- install.sh, compile.sh       register and build
|-- models/model_chess.so            compiled tvm_cch module, aarch64, 5 graph inputs, 21.34 ms
|-- yolov8m_chess_640.onnx           FP32 export, the compile input
|-- end2end_patched_quant.onnx       INT8 QDQ, deployable
|-- best.pt                          Ultralytics training output
|-- test_data/chess_pieces.png
`-- data/DATASETS.md
```

