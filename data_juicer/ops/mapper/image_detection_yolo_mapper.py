from contextlib import contextmanager

import numpy as np

from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.mm_utils import (
    load_data_with_context,
    load_image,
    load_mm_bytes_from_sample,
)
from data_juicer.utils.model_utils import get_model, prepare_model

from ..base_op import OPERATORS, TAGGING_OPS, UNFORKABLE, Mapper
from ..op_fusion import LOADED_IMAGES

OP_NAME = "image_detection_yolo_mapper"

torch = LazyLoader("torch")
ultralytics = LazyLoader("ultralytics")


@contextmanager
def _load_image_slots(sample, context, image_key, image_bytes_key):
    """Load each distinct input once and retain its position in the sample."""
    keys = sample[image_key]
    fallback_paths = {}
    if image_bytes_key in sample and len(set(keys)) < len(keys):
        # The loader deduplicates by path before consulting the bytes column.
        # Keep the usual context key for the first payload under each name.
        variants = {}
        keys = []
        for index, path in enumerate(sample[image_key]):
            payload = load_mm_bytes_from_sample(sample, index, image_bytes_key)
            by_payload = variants.setdefault(path, {})
            # NestedQueryDict requires string keys. NUL cannot occur in a file path.
            key = by_payload.setdefault(payload, f"{path}\0{index}" if by_payload else path)
            keys.append(key)
            if payload is None and key != path:
                fallback_paths[key] = path

    owned = []

    def decode(source):
        # A colliding slot without bytes still falls back to its original path.
        image = load_image(fallback_paths.get(source, source) if isinstance(source, str) else source)
        if not context:
            owned.append(image)
        return image

    try:
        _, images = load_data_with_context(sample, context, keys, decode, mm_bytes_key=image_bytes_key)
        yield keys, images
    finally:
        # Also release earlier images if a later decode fails.
        for image in owned:
            image.close()


@UNFORKABLE.register_module(OP_NAME)
@TAGGING_OPS.register_module(OP_NAME)
@OPERATORS.register_module(OP_NAME)
@LOADED_IMAGES.register_module(OP_NAME)
class ImageDetectionYoloMapper(Mapper):
    """Perform object detection using YOLO on images and return bounding boxes and class
    labels.

    This operator uses a YOLO model to detect objects in images. It processes each image in
    the sample, returning the bounding boxes and class labels for detected objects. The
    operator sets the `bbox_tag` and `class_label_tag` fields in the sample's metadata.
    Both fields have one entry per image and are empty for text-only samples.
    An image without detections has an empty entry in both lists.
    The operator uses a confidence score threshold and IoU
    (Intersection over Union) score threshold to filter detections."""

    _accelerator = "cuda"

    def __init__(self, imgsz=640, conf=0.05, iou=0.5, model_path="yolo11n.pt", *args, **kwargs):
        """
        Initialization method.

        :param imgsz: resolution for image resizing
        :param conf: confidence score threshold
        :param iou: IoU (Intersection over Union) score threshold
        :param model_path: the path to the YOLO model.

        """
        kwargs.setdefault("memory", "800MB")
        super().__init__(*args, **kwargs)

        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou

        self.model_key = prepare_model(model_type="yolo", model_path=model_path)

    def _get_output_features(self, input_features):
        from datasets import List, Value

        meta = (input_features or {}).get(Fields.meta, {})
        if input_features is None or not isinstance(meta, dict):
            return {}
        # Refine empty lists from early batches without replacing cached numeric types.
        output = dict(meta)
        for tag, depth in ((MetaKeys.bbox_tag, 3), (MetaKeys.class_label_tag, 2)):
            leaf = meta.get(tag)
            # Older text-only datasets stored -1 instead of a list of labels.
            legacy_label = tag == MetaKeys.class_label_tag and leaf == Value("int64")
            while isinstance(leaf, List):
                leaf = leaf.feature
            if legacy_label or leaf is None or leaf == Value("null"):
                feature = Value("float32")
                for _ in range(depth):
                    feature = List(feature)
                output[tag] = feature
        return {Fields.meta: output}

    @staticmethod
    def _arrow_result(result, schema):
        # Arrow only accepts one-dimensional NumPy arrays inside list columns.
        for meta in result.get(Fields.meta, []):
            boxes = meta.get(MetaKeys.bbox_tag)
            if boxes is not None:
                meta[MetaKeys.bbox_tag] = [box.tolist() if isinstance(box, np.ndarray) else box for box in boxes]
        return Mapper._arrow_result(result, schema)

    def process_single(self, sample, rank=None, context=False):
        # there is no image in this sample
        if self.image_key not in sample or not sample[self.image_key]:
            # N x M x 4 for N images, M boxes, 4 coords
            sample[Fields.meta][MetaKeys.bbox_tag] = np.empty((0, 0, 4), dtype=np.float32)
            sample[Fields.meta][MetaKeys.class_label_tag] = []
            return sample

        if sample[Fields.meta].get(MetaKeys.bbox_tag) is not None:
            return sample

        with _load_image_slots(sample, context, self.image_key, self.image_bytes_key) as (keys, images):
            model = get_model(self.model_key, rank=rank, use_cuda=self.use_cuda())
            boxes = {}
            labels = {}
            for key, image in images.items():
                result = model(image, imgsz=self.imgsz, conf=self.conf, iou=self.iou, verbose=False)[0]
                boxes[key] = result.boxes.xywh.cpu().numpy()
                labels[key] = result.boxes.cls.cpu().numpy()

            sample[Fields.meta][MetaKeys.bbox_tag] = [boxes[key].copy() for key in keys]
            sample[Fields.meta][MetaKeys.class_label_tag] = [labels[key].copy() for key in keys]
        return sample
