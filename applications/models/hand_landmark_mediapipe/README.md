# hand_landmark_mediapipe

A MediaPipe hand-landmark regressor for R-Car V4H2, at 224x224 resolution. It predicts 21
three-dimensional landmarks together with a hand-presence flag and a handedness score.

For layout and conventions, see [PACKAGE_LAYOUT.md](../../docs/PACKAGE_LAYOUT.md). For
machine-readable facts, see [model.yaml](model.yaml). Where this README and `model.yaml`
disagree, `model.yaml` is correct.

## 1. Specification

Table 1 describes the model interface.

Table 1. Model interface

| Property | Value |
| --- | --- |
| Input | `input_1`, shape `[1, 3, 224, 224]`, RGB CHW float32 in the range `[0, 1]` |
| Preprocessing | Resize to 224x224 with `cv2.resize`, then divide by 255. This is a stretch, not a letterbox, so the aspect ratio is not preserved. |
| Output | `Identity` `[1,63]` and `Identity_3` `[1,63]` hold 21 landmarks with three coordinates each. `Identity_1` `[1,1]` and `Identity_2` `[1,1]` hold the hand-presence flag and the handedness score. |
| Decoding | Reshape each 63-value vector to 21 by 3. Coordinates are in 224-pixel input space, so map them back through the resize. |
| Backend | `tvm_cch` |
| Classes | Not applicable |

## 2. Results

Measured on a Sparrow Hawk V4H2 (Ubuntu 24.04).

This model regresses landmark tensors and the package has no labelled set, so the metric is
per-output agreement with the host INT8 ONNX over 40 images. `Identity` and `Identity_3` hold
the 21 landmarks in 224-pixel input space, so their mean absolute difference is in pixels.

Table 2 gives the measured result.

Table 2. Measured agreement and board latency

| Output | Cosine | Mean absolute difference | Maximum, as % of the reference range |
| --- | --- | --- | --- |
| `Identity` (landmarks) | 0.999615 | 1.369 px | 12.48% |
| `Identity_1` (hand flag) | 0.999441 | 0.0063451 | 5.37% |
| `Identity_2` (handedness) | 0.996567 | 0.028991 | 15.93% |
| `Identity_3` (world landmarks) | 0.981447 | 0.0027905 | 20.10% |

Board inference: 1.63 ms = cnnip 0.90 + cpu 0.73 + dsp 0.00, n = 100.

Verified paths: `latency`, `scripts/eval_host.py`, `scripts/eval_board.py`, and ROS2. Not
verified: the `app` action.

## 3. Package layout

```
hand_landmark_mediapipe/
|-- README.md, model.yaml
|-- reaction.yaml                    compile and app recipe
|-- exec_config.json                 app execution graph
|-- CMakeLists.txt                   declares model(model)
|-- prepostproc.cc                   board-side preprocessing and postprocessing
|-- preprocess.py                    INT8 calibration reader
|-- app_models_requirements.txt      application CSV row
|-- byom_requirements.txt            BYOM CSV row
|-- scripts/                         install.sh, compile.sh, verify_graph.py
|-- models/model.so                  compiled tvm_cch module, aarch64, 1.63 ms
|-- hand_landmark_full.onnx
|-- hand_landmark_full_op13_sim_quant.onnx
|-- test_data/
`-- data/DATASETS.md
```
