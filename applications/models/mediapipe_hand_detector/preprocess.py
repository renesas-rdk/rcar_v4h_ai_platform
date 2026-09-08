import os

import cv2
import numpy as np
from onnxruntime.quantization import CalibrationDataReader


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



# MediaPipe BlazePalm hand detector from qai_hub_models.models.mediapipe_hand.
# Input spec (see ai-hub-models/.../mediapipe_hand/model.py HandDetector.get_input_spec):
#   name="image", shape=(1, 3, 256, 256), dtype=float32, RGB, value_range=(0.0, 1.0)
#
# The detector was trained with MediaPipe's resize_pad (aspect-preserving resize +
# center-pad), so calibration must match. A plain resize distorts the geometry and
# shifts the activation statistics off the trained distribution.
INPUT_SIZE = (256, 256)
MEAN = np.array([0.0, 0.0, 0.0], dtype=np.float32)
STD = np.array([1.0, 1.0, 1.0], dtype=np.float32)


def letterbox(image_rgb: np.ndarray, dst: int) -> np.ndarray:
    """Aspect-preserving resize into dst x dst with zero center-pad."""
    h, w = image_rgb.shape[:2]
    scale = dst / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_top = (dst - nh) // 2
    pad_left = (dst - nw) // 2
    canvas = np.zeros((dst, dst, 3), dtype=resized.dtype)
    canvas[pad_top:pad_top + nh, pad_left:pad_left + nw] = resized
    return canvas


def preprocess_image(image_path, preprocess, data_order="channels_last"):
    ext = os.path.splitext(image_path)[1].lower()

    if ext == ".npy":
        image_data = np.load(image_path).astype(np.float32)
        if image_data.ndim == 3:
            image_data = np.expand_dims(image_data, 0)
        if data_order == "channels_first" and image_data.ndim == 4:
            image_data = image_data.transpose(0, 3, 1, 2)
        return image_data

    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = letterbox(image, INPUT_SIZE[0])
    image_data = image.astype(np.float32)

    if preprocess:
        image_data = image_data / 255.0
        image_data = (image_data - MEAN) / STD

    if data_order == "channels_first":
        image_data = image_data.transpose(2, 0, 1)

    image_data = np.expand_dims(image_data, 0)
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


class QuantDataReader(CalibrationDataReader):
    def __init__(
        self,
        deploy_cfg,
        model_cfg,
        calibration_image_paths=None,
        preprocess=True,
        data_order="channels_first",
    ):
        del model_cfg
        self.calibration_image_paths = calibration_image_paths or [resolve_calib_dir()]
        self.enum_data_dicts = []
        self.datasize = 0
        self.input_names = deploy_cfg.onnx_config.input_names
        self.preprocess = preprocess
        self.data_order = data_order
        self.data_list = [
            preprocess_func(path, self.preprocess, data_order=self.data_order)
            for path in self.calibration_image_paths
        ]
        self.full_data_dicts = []
        self.datasize = len(self.data_list[0])
        for i in range(self.datasize):
            data_dict = {}
            for j, input_name in enumerate(self.input_names):
                data_dict.update({input_name: self.data_list[j][i]})
            self.full_data_dicts.append(data_dict)
        self.data_dicts = self.full_data_dicts
        self.pos = -1

    def get_next(self):
        if self.pos >= len(self.data_dicts) - 1:
            return None
        self.pos += 1
        self.enum_data_dicts = iter(self.data_dicts)
        return next(self.enum_data_dicts)

    def rewind(self):
        self.pos = -1
        self.data_dicts = self.full_data_dicts

    def __len__(self):
        return len(self.data_list[0])

    def __getitem__(self, indices):
        assert isinstance(indices, slice)
        start = indices.start
        stop = indices.stop
        self.pos = -1
        self.sub_data_loader = self.full_data_dicts[start:stop]
        self.data_dicts = self.sub_data_loader
        return self
