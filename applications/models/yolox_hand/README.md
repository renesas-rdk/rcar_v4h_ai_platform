# yolox_hand

A YOLOX hand detector for R-Car V4H2. It detects a single class at 640x640 resolution.

For layout and conventions, see [PACKAGE_LAYOUT.md](../../docs/PACKAGE_LAYOUT.md). For
machine-readable facts, see [model.yaml](model.yaml). Where this README and `model.yaml`
disagree, `model.yaml` is correct.

## 1. Specification

Table 1 describes the model interface.

Table 1. Model interface

| Property | Value |
| --- | --- |
| Input | `images`, shape `[1, 3, 640, 640]`, RGB CHW float32 in the range `[0, 255]` |
| Preprocessing | Letterbox to 640x640, pad color `(114,114,114)`, aligned top-left |
| Output | Three raw heads: `[1,6,80,80]`, `[1,6,40,40]`, and `[1,6,20,20]`, at strides 8, 16, and 32 |
| Decoding | Six channels per anchor: four box values, one objectness value, and one class score. |
| Backend | `tvm_cch` |
| Classes | `hand` |

## 2. Results

Measured on a Sparrow Hawk V4H2 (Ubuntu 24.04).

This package has no labelled validation set, so there is no mAP. The metric is agreement with
the host INT8 ONNX over 150 `selected_hands` images at conf 0.25 and an Intersection over Union
(IoU) threshold of 0.5.

Table 2 gives the measured result.

Table 2. Measured agreement and board latency

| Quantity | Value |
| --- | --- |
| Host detections (`end2end_patched_quant.onnx`) | 40 |
| Board detections (`models/model.so`) | 37 |
| Recall / precision against the host | 92.50% / 100.00% |
| Mean IoU of matched boxes | 0.8754 |
| Mean absolute score difference | 0.1986 |
| Board inference | 6.87 ms = cnnip 4.91 + cpu 1.96 + dsp 0.00, n = 100 |

This is the weakest host-to-board agreement of the seven packages in this repository. Three of
the forty host detections drop below conf 0.25 on the board and the matched boxes sit at IoU
0.88, against 0.96 to 0.99 elsewhere. It is not a threshold artefact: at conf 0.10 the picture
is the same, recall 90.57% and IoU 0.8726. Treat 0.25 as a soft threshold for this model, and
do not tighten it without re-measuring.

Verified paths: `latency`, `scripts/eval_host.py`, `scripts/eval_board.py`, and ROS2. Not
verified: the `app` action.

## 3. Package layout

```
yolox_hand/
|-- README.md, model.yaml
|-- reaction.yaml                    compile and app recipe
|-- exec_config.json                 app execution graph
|-- CMakeLists.txt                   declares model(model)
|-- prepostproc.cc                   board-side preprocessing and postprocessing
|-- preprocess.py                    INT8 calibration reader
|-- app_models_requirements.txt      application CSV row
|-- byom_requirements.txt            BYOM CSV row
|-- scripts/                         install.sh, compile.sh, verify_graph.py
|-- models/model.so                  compiled tvm_cch module, aarch64, 6.87 ms
|-- yolox_hand_op13_fp32.onnx
|-- yolox_hand_op13_sim_quant.onnx
|-- test_data/
`-- data/DATASETS.md
```

