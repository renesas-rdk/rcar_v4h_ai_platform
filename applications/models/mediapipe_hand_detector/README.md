# mediapipe_hand_detector

A MediaPipe BlazePalm hand and palm detector for R-Car V4H2, at 256x256 resolution.

For layout and conventions, see [PACKAGE_LAYOUT.md](../../docs/PACKAGE_LAYOUT.md). For
machine-readable facts, see [model.yaml](model.yaml). Where this README and `model.yaml`
disagree, `model.yaml` is correct.

## 1. Specification

Table 1 describes the model interface.

Table 1. Model interface

| Property | Value |
| --- | --- |
| Input | `image`, shape `[1, 3, 256, 256]`, RGB CHW float32 in the range `[0, 1]` |
| Preprocessing | Letterbox to 256x256, then divide by 255 |
| Output | `box_coords`, shape `[1,2944,18]`, and `box_scores`, shape `[1,2944,1]` |
| Decoding | Single Shot Detector (SSD) style. Decode the 2944 anchor boxes against the BlazePalm anchor grid, apply sigmoid to the scores, then apply Non-Maximum Suppression (NMS). |
| Backend | `tvm_cch` |
| Classes | `palm` |

## 2. Results

Measured on a Sparrow Hawk V4H2 (Ubuntu 24.04).

This model emits raw SSD anchor tensors and the package has no labelled set, so the metric is
per-output agreement with the host INT8 ONNX over 40 images, not mAP.

Table 2 gives the measured result.

Table 2. Measured agreement and board latency

| Output | Cosine | Mean absolute difference | Maximum, as % of the reference range |
| --- | --- | --- | --- |
| `box_coords` | 0.998456 | 0.75571 | 4.71% |
| `box_scores` | 0.999423 | 1.4899 | 8.24% |

Board inference: 2.52 ms = cnnip 1.70 + cpu 0.82 + dsp 0.00, n = 100.

Verified paths: `latency`, `scripts/eval_host.py`, `scripts/eval_board.py`, and ROS2. Not
verified: the `app` action.

## 3. Package layout

```
mediapipe_hand_detector/
|-- README.md, model.yaml
|-- reaction.yaml                    compile and app recipe
|-- exec_config.json                 app execution graph
|-- CMakeLists.txt                   declares model(model)
|-- prepostproc.cc                   board-side preprocessing and postprocessing
|-- preprocess.py                    INT8 calibration reader
|-- app_models_requirements.txt      application CSV row
|-- byom_requirements.txt            BYOM CSV row
|-- scripts/                         install.sh, compile.sh, verify_graph.py
|-- models/model.so                  compiled tvm_cch module, aarch64, 2.52 ms
|-- hand_detector_opset18.onnx
|-- hand_detector_opset18_sim_quant.onnx
|-- test_data/
`-- data/DATASETS.md
```