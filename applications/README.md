# applications

This directory holds the per-model application packages that REACTION consumes. Each
subdirectory of `models/` is a self-contained package that describes one inference application.
REACTION compiles the package into a Tensor Virtual Machine (TVM) shared object, bundles it with
its preprocessing and postprocessing code, deploys it to an R-Car V4H2 board, and runs it end to
end.

## Where to start

Table 1 lists the documents that describe this directory.

Table 1. Reference documents

| Document | Purpose |
| --- | --- |
| [docs/PACKAGE_LAYOUT.md](docs/PACKAGE_LAYOUT.md) | The normative package standard: directory layout, naming rules, `model.yaml`, and how to add a model. |
| [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md) | Issues that occur regardless of which model you build. Read this before you debug anything. |
| [UBUNTU_BOARD_REACTION_SETUP.md](UBUNTU_BOARD_REACTION_SETUP.md) | How to install the board-side Remote Procedure Call (RPC) server on an Ubuntu board with `setup_sh_rpc_server.sh`, and how to start it before an evaluation session. |
| [_template/](_template) | The package skeleton that `tools/new_model.py` copies. |
| [docs/templates/](docs/templates) | Templates for `README.md` and `model.yaml`. |

## Models

Table 2 lists the packages in this directory. The agreement rows quote recall and precision
at an Intersection over Union (IoU) threshold of 0.5, and the mean IoU of the matched boxes.

Table 2. Model packages

Every package is `tvm_cch`, and every compiled `.so` in this directory is byte identical to the
copy deployed in `cong_ws/ros2_ws/src` and to the copy running on the board. All seven were
measured on the same Sparrow Hawk V4H2 (Ubuntu 24.04).

| Package | Task | Metric | Board latency | Verified |
| --- | --- | --- | --- | --- |
| [yolov8m_chess_640](models/yolov8m_chess_640) | 12-class chess-piece detection, 640x640 | mAP@0.5 95.53% on board | 21.34 ms | latency, eval_host, eval_board, ROS2 |
| [yolov8n_rps_full](models/yolov8n_rps_full) | 3-class rock-paper-scissors detection, 640x640 | mAP@0.8 99.01% on board | 12.51 ms | latency, eval_host, eval_board, ROS2 |
| [yolox_soft](models/yolox_soft) | 5-class soft-object detection, 640x640 | agreement 100.00% / 100.00%, IoU 0.9802 | 11.80 ms | latency, eval_host, eval_board, ROS2 |
| [yolox_rps](models/yolox_rps) | 3-class rock-paper-scissors detection, 640x640 | agreement 98.18% / 98.18%, IoU 0.9634 | 5.54 ms | latency, eval_host, eval_board, ROS2 |
| [yolox_hand](models/yolox_hand) | Single-class hand detection, 640x640 | agreement 92.50% / 100.00%, IoU 0.8754 | 6.87 ms | latency, eval_host, eval_board, ROS2 |
| [mediapipe_hand_detector](models/mediapipe_hand_detector) | BlazePalm hand detection, 256x256 | cosine 0.9985 / 0.9994 per output | 2.52 ms | latency, eval_host, eval_board, ROS2 |
| [hand_landmark_mediapipe](models/hand_landmark_mediapipe) | 21-point hand-landmark regression, 224x224 | cosine 0.9996 on the landmark tensor | 1.63 ms | latency, eval_host, eval_board, ROS2 |

Two metrics appear in that column, and they are not comparable. The two YOLOv8 packages have a
labelled validation set, so they report mAP. The other five do not, so they report agreement
with the host INT8 ONNX: recall / precision of the board's detections against the host's, or
per-output cosine for the two models that regress tensors rather than boxes. Agreement says the
artifact survived compilation. It says nothing about whether the model is any good. Add a
labelled set and `scripts/eval_board.py` reports mAP for those packages too.

## Add a model

1. Generate the package from the template:

   ```bash
   python3 applications/tools/new_model.py my_model --key model_my --type OD \
       --onnx /path/to/my_model.onnx --classes cat,dog
   ```

   The script reads the input and output names and shapes out of the ONNX file, substitutes
   every placeholder, and prints each file that
   still contains a placeholder, a `TODO` marker, or a `TBD` marker.

2. Complete the marked work: the decode function in `prepostproc.cc`, the `postprocess()`
   function in `scripts/common.py`, and each `null` in `model.yaml`.
3. Record the download link for the calibration and validation sets in `data/DATASETS.md`.
   Do not record a location on disk: it is specific to one machine. The scripts read
   `CALIB_DIR` and `VALID_DIR` from the environment.
4. Run `models/my_model/scripts/install.sh` to copy the package into the REACTION tree and
   register both Comma-Separated Values (CSV) rows.
5. Run `models/my_model/scripts/compile.sh` to compile and link the shared object. It
   quantizes first when the compile input is an FP32 export, and skips quantization when
   the input is already INT8 QDQ. See
   [docs/PACKAGE_LAYOUT.md](docs/PACKAGE_LAYOUT.md), "Compile input".
6. Measure the accuracy and the latency, then write the measured values into the `verified`
   block of `model.yaml` and into section 2 of the README.

Keep `preprocess.py` and `prepostproc.cc::preprocess_input()` in lockstep. They are calibration
and runtime for the same quantization, so any divergence degrades board accuracy without
producing an error. `yolov8n_rps_full` documents a live example of this defect.

## Build and run an existing package

Every package carries its own scripts, so the flow is the same for all of them:

```bash
P=rcar_v4h_ai_platform/applications/models/<package>
$P/scripts/install.sh
# Set convert_configs.tvm.host in models/<package>/reaction.yaml to your board address.
models/<package>/scripts/compile.sh
```

The application then runs on the board and writes annotated output images to
`/home/root/output_images/`.
