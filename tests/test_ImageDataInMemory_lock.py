from decimal import Decimal
import numpy as np
import os
from pathlib import Path
from PIL import Image
from robotdataprocess.data_types.ImageData.ImageData import ImageData
from robotdataprocess.data_types.ImageData.ImageDataInMemory import ImageDataInMemory
from robotdataprocess.ros.Ros2BagWrapper import Ros2BagWrapper
from rosbags.typesys import Stores, get_typestore
import tempfile
from typing import List, Optional
import unittest
from unittest import mock


def _write_ros2_mono_bag(bag_path: Path, topic: str, payloads: List[Optional[bytes]], stamps_ns: List[int]) -> None:
    """Write a ROS2 bag of 2x3 mono8 Image messages with the given raw payloads (None writes no messages)."""
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    ImageMsg = typestore.types['sensor_msgs/msg/Image']
    Header = typestore.types['std_msgs/msg/Header']
    Time = typestore.types['builtin_interfaces/msg/Time']
    with Ros2BagWrapper._create_writer2(bag_path) as writer:
        conn = writer.add_connection(topic, ImageMsg.__msgtype__, typestore=typestore)
        for payload, stamp_ns in zip(payloads, stamps_ns):
            msg = ImageMsg(header=Header(stamp=Time(sec=stamp_ns // 10**9, nanosec=stamp_ns % 10**9), frame_id='cam_f'),
                           height=2, width=3, encoding='mono8', is_bigendian=0, step=3,
                           data=np.frombuffer(payload, dtype=np.uint8))
            writer.write(conn, stamp_ns, typestore.serialize_cdr(msg, ImageMsg.__msgtype__))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestImageDataInMemoryLock(unittest.TestCase):
    """Locks ImageDataInMemory behaviour not covered by test_ImageDataInMemory.py."""

    tmpdir: tempfile.TemporaryDirectory
    tmp: Path

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_invalidate_cache_is_noop(self):
        """_invalidate_cache returns None."""
        data = ImageDataInMemory('c', [Decimal('1')], 1, 1, ImageData.ImageEncoding.Mono8, np.zeros((1, 1, 1), np.uint8))
        self.assertIsNone(data._invalidate_cache())

    def test_from_ros2_bag_skips_malformed_message(self):
        """A malformed message leaves a zero image slot but its timestamp is still recorded."""
        bag_path = self.tmp / 'bag'
        good_0 = bytes([1, 2, 3, 4, 5, 6])
        bad = bytes([9, 9, 9, 9, 9])
        good_2 = bytes([60, 50, 40, 30, 20, 10])
        stamps_ns: List[int] = [5_250_000_000, 5_500_000_000, 6_000_000_001]
        _write_ros2_mono_bag(bag_path, '/img', [good_0, bad, good_2], stamps_ns)
        with mock.patch('builtins.print') as printed:
            data = ImageDataInMemory.from_ros2_bag(bag_path, '/img', self.tmp / 'out')
        failure_calls: List[tuple] = []
        for call in printed.call_args_list:
            if call[0][0] == "Failure decoding image msg: ":
                failure_calls.append(call[0])
        self.assertEqual(len(failure_calls), 1)
        self.assertIsInstance(failure_calls[0][1], ValueError)
        expected = np.array([[[1, 2, 3], [4, 5, 6]], [[0, 0, 0], [0, 0, 0]], [[60, 50, 40], [30, 20, 10]]],
                            dtype=np.uint8)
        np.testing.assert_array_equal(np.asarray(data.images), expected)
        self.assertEqual((data.frame_id, data.height, data.width, data.encoding),
                         ('cam_f', 2, 3, ImageData.ImageEncoding.Mono8))
        self.assertEqual([float(t) for t in data.timestamps], [5.25, 5.5, 6.000000001])
        attributes = (self.tmp / 'out' / 'attributes.txt').read_text()
        self.assertEqual(attributes, "image_shape: (2, 3)\nframe_id: cam_f\nheight: 2\nwidth: 3\n"
                                     "encoding: ImageEncoding.Mono8\n")

    def test_from_ros2_bag_empty_topic_raises(self):
        """A topic with no messages fails with UnboundLocalError."""
        # NOTE: locks current behaviour; suspected bug: `img` is unbound when the topic has no messages
        bag_path = self.tmp / 'empty'
        _write_ros2_mono_bag(bag_path, '/img', [], [])
        with self.assertRaises(UnboundLocalError):
            ImageDataInMemory.from_ros2_bag(bag_path, '/img', self.tmp / 'out')

    def test_from_npy_files_sorts_numerically(self):
        """Files are ordered by numeric timestamp, not lexicographically."""
        for name, value in (('100.0', 3.0), ('9.5', 1.0), ('10.25', 2.0)):
            np.save(self.tmp / f'{name}.npy', np.full((2, 2), value, dtype=np.float32))
        data = ImageDataInMemory.from_npy_files(self.tmp, 'd')
        np.testing.assert_array_equal(data.timestamps, np.array([Decimal('9.5'), Decimal('10.25'), Decimal('100.0')]))
        self.assertEqual([float(img[0, 0]) for img in data.images], [1.0, 2.0, 3.0])

    def test_from_npy_files_three_channel_raises(self):
        """A 3-channel float32 npy has no encoding."""
        np.save(self.tmp / '1.0.npy', np.zeros((2, 2, 3), dtype=np.float32))
        with self.assertRaisesRegex(NotImplementedError, "w/ 3 channel"):
            ImageDataInMemory.from_npy_files(self.tmp, 'd')

    def test_from_npy_files_uint8_raises(self):
        """A Mono8 npy is rejected as only _32FC1 is supported."""
        np.save(self.tmp / '1.0.npy', np.zeros((2, 2), dtype=np.uint8))
        with self.assertRaisesRegex(NotImplementedError, "not ImageEncoding.Mono8"):
            ImageDataInMemory.from_npy_files(self.tmp, 'd')

    def test_from_image_files_unsupported_encoding_raises(self):
        """An encoding other than RGB8/Mono8 raises (reachable only by patching from_pillow_str)."""
        Image.fromarray(np.zeros((2, 2), np.uint8), mode='L').save(self.tmp / '1.0.png')
        with mock.patch.object(ImageData.ImageEncoding, 'from_pillow_str', return_value=ImageData.ImageEncoding._32FC1):
            with self.assertRaisesRegex(NotImplementedError, "Only RGB8 & Mono8"):
                ImageDataInMemory.from_image_files(self.tmp, 'c')

    def test_downscale_by_factor_multichannel(self):
        """A 4-D Mono8 image array keeps its channel axis and averages 2x2 blocks."""
        images = np.zeros((1, 4, 4, 3), dtype=np.uint8)
        for channel in range(3):
            images[0, :, :, channel] = (np.arange(16, dtype=np.uint8).reshape(4, 4) * 4 + channel * 10)
        data = ImageDataInMemory('c', [Decimal('1')], 4, 4, ImageData.ImageEncoding.Mono8, images)
        data.downscale_by_factor(2)
        self.assertEqual((data.height, data.width), (2, 2))
        self.assertEqual(data.images.shape, (1, 2, 2, 3))

        # Independent check: each output pixel is the mean of its 2x2 source block
        expected = images.reshape(1, 2, 2, 2, 2, 3).mean(axis=(2, 4)).astype(np.uint8)
        np.testing.assert_array_equal(data.images, expected)
        np.testing.assert_array_equal(data.images[0, :, :, 0], np.array([[10, 18], [42, 50]], dtype=np.uint8))


    def test_downscale_by_factor_non_square_factor_four(self):
        """A 4x8 image at factor 4 keeps (h, w) order and bilinearly samples each block's central 2x2."""
        images = np.zeros((1, 4, 8), dtype=np.uint8)
        images[0, 1:3, 1:3] = [[40, 40], [80, 80]]
        images[0, 1:3, 5:7] = 8
        images[0, 0, 0] = 160
        images[0, 3, 7] = 240
        data = ImageDataInMemory('c', [Decimal('1')], 4, 8, ImageData.ImageEncoding.Mono8, images)
        data.downscale_by_factor(4)
        self.assertEqual((data.height, data.width, data.images.shape), (1, 2, (1, 1, 2)))

        # Hand computed: only each block's central 2x2 contributes (60 and 8); block corners are ignored
        np.testing.assert_array_equal(data.images, np.array([[[60, 8]]], dtype=np.uint8))

    def test_downscale_by_factor_height_not_divisible_raises(self):
        """A height not divisible by the scale raises even when the width is."""
        data = ImageDataInMemory('c', [Decimal('1')], 9, 10, ImageData.ImageEncoding.Mono8, np.zeros((1, 9, 10), np.uint8))
        with self.assertRaisesRegex(ValueError, r"Scale factor 2 must evenly divide both height \(9\) and width \(10\)"):
            data.downscale_by_factor(2)
        self.assertEqual((data.height, data.width), (9, 10))

    def test_from_ros2_bag_times_dtype_and_large_stamp(self):
        """times.npy is float128 and holds a large epoch stamp at float64 precision."""
        # NOTE: locks current behaviour; suspected bug: Decimal -> float128 goes via float64, losing nanoseconds
        bag_path = self.tmp / 'epoch'
        _write_ros2_mono_bag(bag_path, '/img', [bytes(range(6))], [1700000000_123456789])
        data = ImageDataInMemory.from_ros2_bag(bag_path, '/img', self.tmp / 'out_epoch')
        times: np.ndarray = np.load(self.tmp / 'out_epoch' / 'times.npy')
        self.assertEqual(times.dtype, np.float128)
        self.assertEqual(times[0], np.float128(1700000000.123456789))
        self.assertEqual(data.timestamps[0], Decimal('1700000000.1234567165'))


if __name__ == "__main__":
    unittest.main()
