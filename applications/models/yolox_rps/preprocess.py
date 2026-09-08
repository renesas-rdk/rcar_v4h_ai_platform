"""Calibration preprocessing for the YOLOX-m `yolox_rps` BYOM model.

This module exposes a `QuantDataReader` (an onnxruntime CalibrationDataReader)
that REACTION's quantizer instantiates as `QuantDataReader(deploy_cfg, model_cfg)`
when `experiment.preprocess` points to this file.

YOLOX preprocessing (must match the model's training/export and the C++
`prepostproc.cc` reference in models/yolox_rps):
  * letterbox resize to 640x640, padding colour (114, 114, 114)
  * BGR/PIL -> RGB, layout CHW, batch dim added
  * float32 in the [0, 255] range  (NO /255 normalisation, NO mean/std)

The calibration images are taken from the COCO `train2017` split shipped with
the model. `CALIB_SIZE_LIMIT` caps how many images are loaded into memory so
calibration stays fast and bounded regardless of folder size.
"""

import os

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader
from PIL import Image


# Calibration images are not shipped with this package, and their location on disk is
# machine-specific. The environment variable is the only source. See data/DATASETS.md for the
# link to download the set from.
def resolve_calib_dir():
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


# Folder of calibration images and how many to use (first N after sorting).
CALIB_SIZE_LIMIT = 100
INPUT_SIZE = (640, 640)  # (width, height)
PAD_COLOR = (114, 114, 114)


def letterbox_transform(image, target_size):
    """Resize keeping aspect ratio, pad to target_size with PAD_COLOR."""
    original_width, original_height = image.size
    target_width, target_height = target_size

    scale = min(target_width / original_width, target_height / original_height)
    new_width = int(original_width * scale)
    new_height = int(original_height * scale)

    image_resized = image.resize((new_width, new_height), Image.BILINEAR)

    new_image = Image.new("RGB", (target_width, target_height), PAD_COLOR)
    left = (target_width - new_width) // 2
    top = (target_height - new_height) // 2
    new_image.paste(image_resized, (left, top))
    return new_image


def preprocess_image(image_path, preprocess, data_order="channels_last"):
    ext = os.path.splitext(image_path)[1]

    if ext == ".npy":
        image_data = np.load(image_path).astype(np.float32)
        if image_data.ndim == 3:
            image_data = np.expand_dims(image_data, 0)
        if data_order == "channels_last":
            image_data = image_data.transpose([0, 3, 1, 2])
        return image_data

    image = Image.open(image_path).convert("RGB")
    image = letterbox_transform(image, INPUT_SIZE)
    image_data = np.asarray(image).astype(np.float32)
    if preprocess:  # optional /255 normalisation - YOLOX uses raw [0,255]
        image_data = image_data / 255.0
    image_data = image_data.transpose([2, 0, 1])  # HWC -> CHW
    image_data = np.expand_dims(image_data, 0)  # -> NCHW
    return image_data


def preprocess_func(image_path, preprocess, size_limit=0, data_order="channels_last"):
    if os.path.isfile(image_path):
        images_folder = os.path.dirname(image_path)
        batch_filenames = [os.path.basename(image_path)]
    else:
        images_folder = image_path
        image_names = sorted(os.listdir(images_folder))
        if size_limit > 0 and len(image_names) >= size_limit:
            batch_filenames = image_names[:size_limit]
        else:
            batch_filenames = image_names

    unconcatenated_batch_data = []
    for i, image_name in enumerate(batch_filenames):
        image_filepath = os.path.join(images_folder, image_name)
        image_data = preprocess_image(image_filepath, preprocess, data_order=data_order)
        unconcatenated_batch_data.append(image_data)
        assert unconcatenated_batch_data[0].shape == unconcatenated_batch_data[i].shape, (
            f"image shape is not matched: {batch_filenames[0]} "
            f"{unconcatenated_batch_data[0].shape} vs {batch_filenames[i]} "
            f"{unconcatenated_batch_data[i].shape}"
        )

    batch_data = np.concatenate(np.expand_dims(unconcatenated_batch_data, axis=0), axis=0)
    return batch_data


def _resolve_input_names(deploy_cfg):
    """Use the configured input names, but fall back to the real ONNX input
    name(s) so calibration feeds the correct key (this model's input is
    'images', not the framework default 'input')."""
    try:
        names = list(deploy_cfg.onnx_config.input_names)
    except Exception:
        names = []
    try:
        model_path = deploy_cfg.model[0]
        onnx_inputs = [i.name for i in onnx.load(model_path).graph.input]
        if onnx_inputs and (not names or names != onnx_inputs):
            return onnx_inputs
    except Exception:
        pass
    return names or ["images"]


class QuantDataReader(CalibrationDataReader):
    def __init__(
        self,
        deploy_cfg,
        model_cfg,
        calibration_image_paths=None,
        preprocess=False,  # YOLOX expects raw [0,255] float32
        data_order="channels_last",
    ):
        if calibration_image_paths is None:
            calibration_image_paths = [resolve_calib_dir()]
        self.calibration_image_paths = calibration_image_paths or [resolve_calib_dir()]
        self.preprocess = preprocess
        self.data_order = data_order
        self.input_names = _resolve_input_names(deploy_cfg)

        self.data_list = [
            preprocess_func(
                path, self.preprocess, size_limit=CALIB_SIZE_LIMIT, data_order=self.data_order
            )
            for path in self.calibration_image_paths
        ]
        self.datasize = len(self.data_list[0])

        self.full_data_dicts = []
        for i in range(self.datasize):
            data_dict = {}
            for j, input_name in enumerate(self.input_names):
                data_dict[input_name] = self.data_list[j][i]
            self.full_data_dicts.append(data_dict)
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
        return len(self.data_list[0])

    def __getitem__(self, indices):
        assert isinstance(indices, slice)
        self.pos = -1
        self.data_dicts = self.full_data_dicts[indices.start : indices.stop]
        return self
