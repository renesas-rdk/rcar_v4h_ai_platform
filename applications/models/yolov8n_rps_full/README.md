# yolov8n_rps_full

A YOLOv8n rock-paper-scissors hand-gesture detector for R-Car V4H2. It classifies three classes
at 640x640 resolution.

For layout and conventions, see [PACKAGE_LAYOUT.md](../../docs/PACKAGE_LAYOUT.md). For
machine-readable facts, see [model.yaml](model.yaml). Where this README and `model.yaml`
disagree, `model.yaml` is correct.

## 1. Specification

Table 1 describes the model interface.

Table 1. Model interface

| Property | Value |
| --- | --- |
| Input | `images`, shape `[1,3,640,640]`, RGB CHW float32 in the range `[0, 1]`, divided by 255, no mean or standard deviation |
| Preprocessing | Letterbox to 640x640, black `(0,0,0)` padding, centered. `prepostproc.cc` pads gray `(114,114,114)` instead, an unresolved divergence recorded in `model.yaml`. |
| Output | `output0`, shape `[1,7,8400]`. Channels 0 to 3 hold `cx,cy,w,h` in 640-pixel space. Channels 4 to 6 hold per-class scores. |
| Decoding | The graph applies sigmoid internally. Reverse the letterbox, then apply per-class Non-Maximum Suppression (NMS). |
| Backend | `tvm_cch`. The Convolutional Neural Network Intellectual Property (CNNIP) block runs the convolutions and one Arm A76 thread runs the Distribution Focal Loss (DFL) decode tail. No CEVA-SDT license is required, and the Digital Signal Processor (DSP) stays free. |
| Classes | Identifiers 0 to 2: `paper`, `rock`, `scissor` |

## 2. Results

Table 2 gives the accuracy and latency measured on a V4H2 Sparrow Hawk board
running Ubuntu 24.04, over a 150-image set at a confidence threshold of 0.5 and an Intersection
over Union (IoU) threshold of 0.8.

Table 2. Measured accuracy and board latency

| Configuration | mAP@0.8 | Board inference |
| --- | --- | --- |
| Host FP32 (`yolov8n_rps_full.onnx`) | 98.35% | - |
| Host INT8 (`end2end_patched_quant.onnx`) | 99.01% | - |
| Board `tvm_cch` (`models/model_detect0.so`) | 99.01% | 12.51 ms, approximately 80 fps |

At n=100 the per-core split of the 12.51 ms total is 2.43 ms on the CNNIP, 10.08 ms on the CPU,
and 0.00 ms on the DSP. The board result matches the host INT8 result exactly, per class, at
99.01 for each of the three classes.

Interpret the mAP with care: the evaluation set is the calibration set. That is why the INT8
model scores above the FP32 model, because Post-Training Quantization (PTQ) was fitted on exactly
these 150 images. These numbers verify host-to-board agreement, and they do not estimate
generalization. Set `$VALID_DIR` to a held-out set to measure generalization. See
[data/DATASETS.md](data/DATASETS.md).

The CPU tail dominates this model. CNNIP work accounts for only 2.43 ms, because YOLOv8n is
small, while the DFL decode tail costs approximately 10 ms on one A76 thread regardless of
backbone size. Almost all of the `tvm_cch` latency is therefore tail, which makes this the model
where moving the tail off the A76 would pay off most.

Verified paths: the `latency` action, `scripts/eval_host.py`, `scripts/eval_board.py`, and
ROS2. Not verified: the `app` action.

The metric is 101-point interpolated Average Precision (AP), implemented in
`scripts/common.py::average_precision`.

## 3. Package layout

```
yolov8n_rps_full/
|-- README.md, model.yaml
|-- reaction.yaml                    compile and app recipe, task tvm_cch
|-- exec_config.json                 app execution graph, carries "input_name": "images"
|-- CMakeLists.txt                   declares model(model_detect0)
|-- prepostproc.cc                   board-side letterbox, 7-channel decode, NMS, and drawing
|-- preprocess.py                    INT8 calibration reader, 640, black-padded letterbox
|-- app_models_requirements.txt      application CSV row
|-- byom_requirements.txt            BYOM CSV row
|-- scripts/
|   |-- common.py                    letterbox, decode, NMS, and 101-point AP
|   |-- eval_host.py                 host mAP, modes -ra onnx and -ra qdq
|   |-- eval_board.py                board mAP over TVM RPC, applies the input quantization
|   |-- verify_graph.py              print the compiled graph's real inputs
|   `-- install.sh, compile.sh       register and build
|-- models/model_detect0.so          compiled tvm_cch module, aarch64, 5 graph inputs, 12.51 ms
|-- yolov8n_rps_full.onnx            FP32 export, the compile input
|-- end2end_patched_quant.onnx       INT8 QDQ, deployable
|-- test_data/test_scissor.jpg
`-- data/DATASETS.md
```

