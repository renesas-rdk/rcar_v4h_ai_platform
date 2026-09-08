"""INT8 calibration reader for {{MODEL_NAME}}.

REACTION instantiates ``QuantDataReader`` during ``quantize_onnx``. It must produce tensors
numerically identical to ``prepostproc.cc::preprocess_input()``, they are calibration and
runtime for the same quantization, and any divergence silently degrades board accuracy.

Calibration images are not shipped with the package, and their location on disk is
machine-specific, so ``$CALIB_DIR`` is the only source. See ``data/DATASETS.md`` for the
link to download the set from.

The path resolves inside the compile container, which bind-mounts ``<reaction-root>/models``
at ``/workspace/models``, so it must sit under a bind-mounted root such as ``/opt/rcar-xos``.
"""

import os

import numpy as np
from onnxruntime.quantization import CalibrationDataReader
from PIL import Image

# --- model contract; keep in sync with model.yaml and prepostproc.cc ---------------------------
INPUT_SIZE = {{INPUT_SIZE_WH}}      # (width, height)
PAD_COLOR = (114, 114, 114)
NORMALIZE_255 = True                # True -> /255 ([0,1] models). False -> raw [0,255] (YOLOX).
MEAN = [0.0, 0.0, 0.0]
STD = [1.0, 1.0, 1.0]

MAX_CALIB_IMAGES = 200
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def resolve_calib_dir() -> str:
    d = os.environ.get("CALIB_DIR")
    if not d:
        raise FileNotFoundError(
            "calibration dataset location is not set.\n"
            "  export CALIB_DIR=/path/to/calibration/images\n"
            "  See data/DATASETS.md for the link to download it from.\n"
            "  The path resolves inside the compile container, so it must sit under a\n"
            "  bind-mounted root such as /opt/rcar-xos."
        )
    if not os.path.isdir(d):
        raise FileNotFoundError(f"calibration directory not found: {d!r} (from $CALIB_DIR)")
    return d


def letterbox(image: Image.Image, size, pad_color=PAD_COLOR, align="center") -> Image.Image:
    """Aspect-preserving resize onto a `size` canvas. `align`: "center" or "top-left"."""
    tw, th = size
    ow, oh = image.size
    scale = min(tw / ow, th / oh)
    nw, nh = int(ow * scale), int(oh * scale)
    canvas = Image.new("RGB", (tw, th), pad_color)
    off = ((tw - nw) // 2, (th - nh) // 2) if align == "center" else (0, 0)
    canvas.paste(image.resize((nw, nh), Image.BILINEAR), off)
    return canvas


def preprocess_image(path: str) -> np.ndarray:
    """One image -> NCHW float32 [1,3,H,W]. must match prepostproc.cc::preprocess_input()."""
    if path.endswith(".npy"):
        arr = np.load(path).astype(np.float32)
        return arr[None] if arr.ndim == 3 else arr

    img = letterbox(Image.open(path).convert("RGB"), INPUT_SIZE)
    arr = np.asarray(img).astype(np.float32)
    if NORMALIZE_255:
        arr /= 255.0
    arr = arr.transpose(2, 0, 1)                      # HWC -> CHW
    for c in range(arr.shape[0]):
        arr[c] = (arr[c] - MEAN[c]) / STD[c]
    return np.ascontiguousarray(arr[None])


def list_calib_images(folder: str, limit: int):
    names = sorted(n for n in os.listdir(folder) if n.lower().endswith(IMAGE_EXTS))
    if not names:
        raise FileNotFoundError(f"no images ({', '.join(IMAGE_EXTS)}) under {folder!r}")
    return [os.path.join(folder, n) for n in names[:limit]] if limit > 0 else \
           [os.path.join(folder, n) for n in names]


class QuantDataReader(CalibrationDataReader):
    """Calibration reader consumed by REACTION's `quantize_onnx` step."""

    def __init__(self, deploy_cfg, model_cfg, calibration_image_paths=None,
                 size_limit=MAX_CALIB_IMAGES, **_ignored):
        folder = calibration_image_paths[0] if calibration_image_paths else resolve_calib_dir()
        self.files = list_calib_images(folder, size_limit)
        self.input_names = deploy_cfg.onnx_config.input_names
        print(f"[QuantDataReader] {len(self.files)} calibration images from {folder}")

        self.full_data_dicts = [
            {name: preprocess_image(f) for name in self.input_names} for f in self.files
        ]
        self.data_dicts = self.full_data_dicts
        self.pos = -1

    def get_next(self):
        if self.pos >= len(self.data_dicts) - 1:
            return None
        self.pos += 1
        return self.data_dicts[self.pos]

    def rewind(self):
        self.pos = -1

    def __len__(self):
        return len(self.data_dicts)

    def __getitem__(self, indices):
        """Slice the reader and reset its iterator (REACTION's sensitive search uses this)."""
        assert isinstance(indices, slice)
        self.pos = -1
        self.data_dicts = self.full_data_dicts[indices.start:indices.stop]
        return self
