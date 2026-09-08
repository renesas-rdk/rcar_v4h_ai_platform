import os

import numpy as np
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


# Calibration images are not shipped (see data/DATASETS.md). Resolved in this order:
#   1. $CALIB_DIR      2. CALIB_DIR_DEFAULT
# Both resolve INSIDE the compile container, which bind-mounts <reaction-root>/models at
# /workspace/models -- a path outside a bind-mounted root will not resolve.


# YOLOv8 chess-pieces model input is 640x640 (yolov8m_chess_640.onnx: images [1,3,640,640]).
MODEL_INPUT_SIZE = (640, 640)


def letterbox_transform(image, target_size):
    # Original image size
    original_width, original_height = image.size

    # Target size (width, height)
    target_width, target_height = target_size

    # Scale the image to fit within the target size while maintaining aspect ratio
    scale = min(target_width / original_width, target_height / original_height)
    new_width = int(original_width * scale)
    new_height = int(original_height * scale)

    # Resize the image with new dimensions
    image_resized = image.resize((new_width, new_height), Image.BILINEAR)

    # Create a new blank image with the target size and black background
    new_image = Image.new("RGB", (target_width, target_height), (114, 114, 114))

    # Paste the resized image onto the center of the new image
    top = (target_height - new_height) // 2
    left = (target_width - new_width) // 2
    new_image.paste(image_resized, (left, top))

    return new_image


def pillar_box_transform(image, target_size, padding_color=(114, 114, 114)):
    original_width, original_height = image.size
    target_width, target_height = target_size
    # Step 3: Calculate the new dimensions
    if original_width / original_height > target_width / target_height:
        # If the image is wider than the target aspect ratio, adjust width
        new_width = target_width
        new_height = int(target_width * original_height / original_width)
    else:
        # If the image is taller than the target aspect ratio, adjust height
        new_height = target_height
        new_width = int(target_height * original_width / original_height)

    # Step 4: Resize the image to the new dimensions while maintaining aspect ratio
    resized_image = image.resize((new_width, new_height), Image.BILINEAR)

    # Step 5: Create a blank canvas with the target size and padding color
    padded_image = Image.new("RGB", (target_width, target_height), padding_color)

    # Step 6: Center the resized image on the canvas
    x_offset = (target_width - new_width) // 2
    y_offset = (target_height - new_height) // 2
    padded_image.paste(resized_image, (x_offset, y_offset))

    return padded_image


def preprocess_image(image_path, preprocess, data_order="channels_last"):
    image_data = None
    ext = os.path.splitext(image_path)[1]
    pil_load = True
    normalization = True

    MEAN = [0.0, 0.0, 0.0]
    STD = [1.0, 1.0, 1.0]

    if ext == ".npy":
        image_data = np.load(image_path).astype(np.float32)
        if image_data.ndim == 3:
            image_data = np.expand_dims(image_data, 0)
        if data_order == "channels_last":
            image_data = image_data.transpose([0, 3, 1, 2])  # transpose to CHW
    else:
        if pil_load:
            print(f"Calib img ptq3{image_path}")
            image = Image.open(image_path)

            if image.size[0] > image.size[1]:
                img = letterbox_transform(image, MODEL_INPUT_SIZE)
            else:
                img = pillar_box_transform(image, MODEL_INPUT_SIZE)
            image = np.array(img)

        image_data = np.asarray(image).astype(np.float32)
        if preprocess:
            image_data = image_data / 255.0

        if image_data.ndim == 2:
            image_data = np.expand_dims(image_data, (0, 1))
        else:
            image_data = image_data.transpose([2, 0, 1])  # transpose to CHW
            if normalization:
                for channel in range(image_data.shape[0]):
                    image_data[channel, :, :] = (image_data[channel, :, :] - MEAN[channel]) / STD[
                        channel
                    ]
            image_data = np.expand_dims(image_data, 0)
    return image_data


def preprocess_func(image_path, preprocess, size_limit=0, data_order="channels_last"):
    if os.path.isfile(image_path):
        images_folder = os.path.dirname(image_path)
        batch_filenames = [os.path.basename(image_path)]
    else:
        images_folder = image_path
        image_names = os.listdir(images_folder)
        if size_limit > 0 and len(image_names) >= size_limit:
            batch_filenames = [image_names[i] for i in range(size_limit)]
        else:
            batch_filenames = image_names
        batch_filenames.sort()
    unconcatenated_batch_data = []

    for i, image_name in enumerate(batch_filenames):
        image_filepath = images_folder + "/" + image_name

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
        calibration_image_paths=None,  # None -> $CALIB_DIR
        preprocess=True,
        data_order="channels_last",
    ):
        self.calibration_image_paths = calibration_image_paths or [resolve_calib_dir()]
        self.preprocess_flag = True
        self.enum_data_dicts = []
        self.datasize = 0
        self.input_names = deploy_cfg.onnx_config.input_names
        self.preprocess = preprocess
        self.data_order = data_order
        self.data_list = [
            preprocess_func(
                self.calibration_image_paths[i], self.preprocess, data_order=self.data_order
            )
            for i in range(len(self.calibration_image_paths))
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
        x = next(self.enum_data_dicts)
        return x

    def rewind(self):
        self.preprocess_flag = True

    def __len__(self):
        return len(self.data_list[0])

    def __getitem__(self, indices):
        """Slice dataloader and reset its iterator

        Returns:
            MMDeployDataReader: This dataloader as iterator.
        """
        assert isinstance(indices, slice)

        start = indices.start
        stop = indices.stop
        self.pos = -1
        self.sub_data_loader = self.full_data_dicts[start:stop]
        self.data_dicts = self.sub_data_loader

        return self
