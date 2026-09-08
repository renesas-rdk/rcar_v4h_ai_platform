# Datasets for mediapipe_hand_detector

Datasets are not committed to this repository, and their location on disk is machine-specific.
This file records only the link to download each set from. Set the environment variable shown in
each table before running the scripts that need it.

## Calibration set

`preprocess.py::QuantDataReader` reads this set during `quantize_onnx`. Table 1 describes it.

Table 1. Calibration set

| Property | Value |
| --- | --- |
| Download link | https://github.com/renesas-rdk/hand_models/tree/main/dataset/scripts/selected_freihand |
| Images used | All |
| Environment variable | `CALIB_DIR` |
| Note | The recorded build calibrated on the hand-landmark package's `selected_hands` set, which holds 224x224 cropped hands while this detector takes 256x256 full frames. Point `CALIB_DIR` at full-frame images before recording an accuracy number. |

```bash
export CALIB_DIR=/path/to/calibration/images
```

The compile container bind-mounts `<reaction-root>/models` at `/workspace/models`, so the
directory that `CALIB_DIR` points to must sit under a bind-mounted root. The path
`/opt/rcar-xos` is bind-mounted, and arbitrary host paths are not. A path outside a bind-mounted
root fails with `FileNotFoundError` during quantization.

## Validation set

`scripts/eval_host.py` and `scripts/eval_board.py` read this set. Table 2 describes it.

Table 2. Validation set

| Property | Value |
| --- | --- |
| Download link | https://github.com/renesas-rdk/hand_models/tree/main/dataset/scripts/selected_freihand |
| Images used | All |
| Environment variable | `VALID_DIR` |
| Layout | `images/` alongside `labels/`, where each label file holds YOLO rows `cls cx cy w h`, normalized |

```bash
export VALID_DIR=/path/to/validation/set
```
