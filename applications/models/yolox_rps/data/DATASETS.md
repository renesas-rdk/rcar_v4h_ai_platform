# Datasets for yolox_rps

Datasets are not committed to this repository, and their location on disk is machine-specific.
This file records only the link to download each set from. Set the environment variable shown in
each table before running the scripts that need it.

## Calibration set

`preprocess.py::QuantDataReader` reads this set during `quantize_onnx`. Table 1 describes it.

Table 1. Calibration set

| Property | Value |
| --- | --- |
| Download link | https://app.roboflow.com/cng-nguyn-vn-reqkz/sami-rockpaperscissors-2goe3/browse |
| Images used | 500 |
| Environment variable | `CALIB_DIR` |
| Note | generic COCO images, not RPS-specific |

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
| Download link | https://app.roboflow.com/cng-nguyn-vn-reqkz/sami-rockpaperscissors-2goe3/browse |
| Images used | 200 |
| Environment variable | `VALID_DIR` |
| Layout | `images/` alongside `labels/`, where each label file holds YOLO rows `cls cx cy w h`, normalized |

```bash
export VALID_DIR=/path/to/validation/set
```
