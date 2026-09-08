# yolox_soft

A YOLOX-m soft-object detector for R-Car V4H2. It classifies five classes at 640x640
resolution, from a model cut before the decode stage.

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
| Output | Three raw heads: `[1,10,80,80]`, `[1,10,40,40]`, and `[1,10,20,20]`, at strides 8, 16, and 32 |
| Decoding | Channels are `[tx, ty, tw, th, obj, cls0.cls4]`. The graph applies sigmoid to `obj` and `cls` internally. Compute `cx=(tx+gx)*stride`, `cy=(ty+gy)*stride`, `bw=exp(tw)*stride`, `bh=exp(th)*stride`, and `score=obj*max(cls)`. |
| Backend | `tvm_cch` |
| Classes | `carrot`, `coke`, `egg`, `pp_cup`, `sponge` |

## 2. Results

Measured on a Sparrow Hawk V4H2 (Ubuntu 24.04).

This package has no labelled validation set, so there is no mAP. The metric is agreement with
the host INT8 ONNX over 40 of the 200 calibration images at conf 0.25 and an Intersection over Union (IoU)
threshold of 0.5: it answers
whether the boxes survive compilation, not whether the model is good. Point `$VALID_DIR` at a
labelled directory and `scripts/eval_board.py` reports mAP@0.5 for host and board as well.

Table 2 gives the measured result.

Table 2. Measured agreement and board latency

| Quantity | Value |
| --- | --- |
| Host detections (`end2end_patched_quant.onnx`) | 88 |
| Board detections (`models/model_detect0.so`) | 88 |
| Recall / precision against the host | 100.00% / 100.00% |
| Mean IoU of matched boxes | 0.9802 |
| Mean absolute score difference | 0.0104 |
| Board inference | 11.80 ms = cnnip 10.75 + cpu 1.05 + dsp 0.00, n = 100 |

Verified paths: `latency`, `scripts/eval_host.py`, `scripts/eval_board.py`, and ROS2. Not
verified: the `app` action.

## 3. Package layout

```
yolox_soft/
|-- README.md, model.yaml
|-- reaction.yaml                    compile and app recipe
|-- exec_config.json                 app execution graph
|-- CMakeLists.txt                   declares model(model_detect0)
|-- prepostproc.cc                   board-side preprocessing and postprocessing
|-- preprocess.py                    INT8 calibration reader
|-- app_models_requirements.txt      application CSV row
|-- byom_requirements.txt            BYOM CSV row
|-- scripts/                         install.sh, compile.sh, verify_graph.py
|-- models/model_detect0.so          compiled tvm_cch module, aarch64, 11.8 ms
|-- yolox_m_soft_cut.onnx
|-- end2end_patched_quant.onnx
|-- test_data/
`-- data/DATASETS.md
```

