import os
import unittest
from io import BytesIO
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, UnidentifiedImageError

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.core.data.dj_dataset import NestedQueryDict
from data_juicer.ops.mapper import image_detection_yolo_mapper
from data_juicer.ops.mapper.image_detection_yolo_mapper import ImageDetectionYoloMapper
from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.mm_utils import load_image
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class ImageDetectionYoloMapperTest(DataJuicerTestCaseBase):
    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "data")
    img1_path = os.path.join(data_path, "img1.png")
    img2_path = os.path.join(data_path, "img2.jpg")
    img3_path = os.path.join(data_path, "img3.jpg")

    def _run_op(self, op, source_list, num_proc=1):
        dataset = Dataset.from_list(source_list)
        if Fields.meta not in dataset.features:
            dataset = dataset.add_column(name=Fields.meta, column=[{}] * dataset.num_rows)
        dataset = dataset.map(op.process, num_proc=num_proc, with_rank=True)
        res_list = dataset.to_list()

        bbox_nums = [[1], [4, 3]]
        for sample, sample_bbn in zip(res_list, bbox_nums):
            for bb, bbn in zip(sample[Fields.meta][MetaKeys.bbox_tag], sample_bbn):
                self.assertEqual(len(bb), bbn)

    def test_segment_mapper(self):
        ds_list = [{"images": [self.img1_path]}, {"images": [self.img2_path, self.img3_path]}]
        # fix params for reproducibility
        op = ImageDetectionYoloMapper(imgsz=640, conf=0.5, iou=0.5, model_path="yolo11n.pt")
        self._run_op(op, ds_list)

    def test_cpu(self):
        ds_list = [{"images": [self.img1_path]}, {"images": [self.img2_path, self.img3_path]}]
        # fix params for reproducibility
        op = ImageDetectionYoloMapper(imgsz=640, conf=0.5, iou=0.5, model_path="yolo11n.pt", accelerator="cpu")
        self._run_op(op, ds_list)

    def test_multi_process(self):
        ds_list = [{"images": [self.img1_path]}, {"images": [self.img2_path, self.img3_path]}]
        # fix params for reproducibility
        op = ImageDetectionYoloMapper(imgsz=640, conf=0.5, iou=0.5, model_path="yolo11n.pt")
        self._run_op(op, ds_list, num_proc=2)


def _image_bytes(size, rotated=False):
    with Image.new("RGBA", size) as image, BytesIO() as buffer:
        exif = Image.Exif()
        if rotated:
            exif[274] = 6
        image.save(buffer, format="PNG", exif=exif)
        return buffer.getvalue()


class BoxMapperInputCases:
    def setUp(self):
        with patch.object(self.module, "prepare_model", return_value="mock"):
            self.op = self.mapper(accelerator="cpu")
        model_patch = patch.object(self.module, "get_model")
        self.model = model_patch.start().return_value
        self.addCleanup(model_patch.stop)
        self.model.side_effect = self.predict

    def predict(self, image, **kwargs):
        self.assertIsInstance(image, Image.Image)
        image.load()
        result = Mock()
        result.boxes.xywh.cpu.return_value.numpy.return_value = np.array([[0, 0, *image.size]], dtype=np.float32)
        result.boxes.cls.cpu.return_value.numpy.return_value = np.array([image.width], dtype=np.float32)
        return [result]

    def test_bytes_with_repeated_name(self):
        first = _image_bytes((2, 3), rotated=True)
        sample = {"images": ["img"] * 3, "image_bytes": [first, _image_bytes((4, 5)), first], Fields.meta: {}}
        sample = Dataset.from_list([sample]).map(self.op.process, with_rank=True).to_list()[0]
        self.assertEqual([call.args[0].size for call in self.model.call_args_list], [(3, 2), (4, 5)])
        boxes = sample[Fields.meta][MetaKeys.bbox_tag]
        self.assertEqual([box[0][2:] for box in boxes], [[3, 2], [4, 5], [3, 2]])
        for call in self.model.call_args_list:
            with self.assertRaises(ValueError):
                call.args[0].load()

    def test_repeated_path(self):
        paths = [ImageDetectionYoloMapperTest.img1_path, ImageDetectionYoloMapperTest.img2_path]
        sample = {"images": [*paths, paths[0]], Fields.meta: {}, Fields.context: {}}
        self.op.process_single(sample, context=True)
        for image in sample[Fields.context].values():
            self.addCleanup(image.close)
        self.assertEqual(self.model.call_count, 2)
        for call, path in zip(self.model.call_args_list, paths):
            self.assertIs(call.args[0], sample[Fields.context][path])
            call.args[0].load()
        boxes = sample[Fields.meta][MetaKeys.bbox_tag]
        self.assertEqual(len(boxes), 3)
        np.testing.assert_array_equal(boxes[0], boxes[2])
        boxes[0][0, 0] = 1
        self.assertEqual(boxes[2][0, 0], 0)
        if self.mapper is ImageDetectionYoloMapper:
            labels = sample[Fields.meta][MetaKeys.class_label_tag]
            self.assertEqual(
                [label.item() for label in labels], [sample[Fields.context][path].width for path in sample["images"]]
            )
            labels[0][0] = -1
            self.assertGreater(labels[2][0], 0)

    def test_inference_error_closes_images(self):
        sample = {"images": ["img"], "image_bytes": [_image_bytes((3, 2))], Fields.meta: {}}
        self.model.side_effect = RuntimeError("model failed")
        with self.assertRaisesRegex(RuntimeError, "model failed"):
            self.op.process_single(sample)
        with self.assertRaises(ValueError):
            self.model.call_args.args[0].load()


class ImageDetectionYoloMapperInputTest(BoxMapperInputCases, unittest.TestCase):
    module = image_detection_yolo_mapper
    mapper = ImageDetectionYoloMapper

    def test_mixed_image_and_text_rows(self):
        from datasets import List, Value

        empty = {"images": [], "image_bytes": [], Fields.meta: {"keep": "text"}}
        image = {"images": ["frame"], "image_bytes": [_image_bytes((3, 2))], Fields.meta: {"keep": "image"}}
        for mode in ({}, {"turbo": True}, {"batch_mode": True}):
            with patch.object(self.module, "prepare_model", return_value="mock"):
                op = self.mapper(accelerator="cpu", num_proc=1, batch_size=2, **mode)
            for rows in ([empty, image], [image, empty]):
                with self.subTest(mode=mode, first=rows[0][Fields.meta]["keep"]):
                    dataset = op.run(Dataset.from_list(rows))
                    types = dataset.features[Fields.meta]
                    self.assertEqual(types[MetaKeys.class_label_tag], List(List(Value("float32"))))
                    self.assertEqual(types[MetaKeys.bbox_tag], List(List(List(Value("float32")))))
                    result = dataset.to_list()
                    self.assertEqual(len(result), 2)
                    for source, actual in zip(rows, result):
                        meta = actual[Fields.meta]
                        self.assertEqual(meta["keep"], source[Fields.meta]["keep"])
                        self.assertEqual(meta[MetaKeys.class_label_tag], [[3.0]] if source["images"] else [])
                        if source["images"]:
                            self.assertIsInstance(meta[MetaKeys.class_label_tag][0][0], float)
                        self.assertEqual(meta[MetaKeys.bbox_tag], [[[0, 0, 3, 2]]] if source["images"] else [])

    def test_reload_text_only_rows_with_scalar_label_sentinel(self):
        from datasets import List, Value

        meta = {"keep": "text", MetaKeys.bbox_tag: [], MetaKeys.class_label_tag: -1}
        self.op.num_proc = 1
        dataset = self.op.run(Dataset.from_list([{"images": [], Fields.meta: meta}]))
        result = dataset.to_list()[0][Fields.meta]
        self.assertEqual(result, {"keep": "text", MetaKeys.bbox_tag: [], MetaKeys.class_label_tag: []})
        self.assertEqual(dataset.features[Fields.meta][MetaKeys.class_label_tag], List(List(Value("float32"))))
        self.model.assert_not_called()

    def test_arrow_rows_keep_nested_predictions(self):
        import pyarrow as pa

        empty = {"images": [], "image_bytes": [], Fields.meta: {"keep": "text"}}
        image = {"images": ["frame"], "image_bytes": [_image_bytes((3, 2))], Fields.meta: {"keep": "image"}}
        for row in (empty, image):
            with self.subTest(row=row[Fields.meta]["keep"]):
                table = self.op.process(pa.Table.from_pylist([row]))
                self.assertIsInstance(table, pa.Table)
                meta = table.to_pylist()[0][Fields.meta]
                self.assertEqual(meta["keep"], row[Fields.meta]["keep"])
                self.assertEqual(meta[MetaKeys.bbox_tag], [[[0, 0, 3, 2]]] if row["images"] else [])
                self.assertEqual(meta[MetaKeys.class_label_tag], [[3.0]] if row["images"] else [])

    def test_refine_empty_box_type_preserves_cached_classes(self):
        from datasets import List, Value

        labels = List(List(Value("int64")))
        empty = List(Value("null"))
        meta = {MetaKeys.class_label_tag: labels, MetaKeys.bbox_tag: empty}
        result = self.op._get_output_features({Fields.meta: meta})[Fields.meta]
        self.assertEqual(result[MetaKeys.class_label_tag], labels)
        self.assertEqual(result[MetaKeys.bbox_tag], List(List(List(Value("float32")))))
        self.assertEqual(meta[MetaKeys.bbox_tag], empty)

    def test_same_name_with_bytes_and_path_fallback(self):
        path = ImageDetectionYoloMapperTest.img1_path
        sample = {"images": [path, path], "image_bytes": [_image_bytes((2, 3)), None], Fields.meta: {}}
        self.op.process_single(sample)
        with Image.open(path) as original:
            self.assertEqual([call.args[0].size for call in self.model.call_args_list], [(2, 3), original.size])

    def test_reuse_distinct_images_under_one_name(self):
        sample = {
            "images": ["img", "img"],
            "image_bytes": [_image_bytes((2, 3)), _image_bytes((4, 5))],
            Fields.meta: {},
            Fields.context: NestedQueryDict(),
        }
        self.op.process_single(sample, context=True)
        for image in sample[Fields.context].values():
            self.addCleanup(image.close)
        first, second = [call.args[0] for call in self.model.call_args_list]
        self.assertIsNot(first, second)
        sample[Fields.meta] = {}
        self.model.reset_mock()
        self.op.process_single(sample, context=True)
        self.assertIs(self.model.call_args_list[0].args[0], first)
        self.assertIs(self.model.call_args_list[1].args[0], second)

    def test_decode_failure_closes_earlier_images(self):
        sample = {"images": ["a", "b"], "image_bytes": [_image_bytes((2, 3)), b"invalid"], Fields.meta: {}}
        first = load_image(sample["image_bytes"][0])
        with patch.object(self.module, "load_image", side_effect=[first, UnidentifiedImageError()]):
            with self.assertRaises(UnidentifiedImageError):
                self.op.process_single(sample)
        with self.assertRaises(ValueError):
            first.load()


if __name__ == "__main__":
    unittest.main()
