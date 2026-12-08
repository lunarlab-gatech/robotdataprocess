import cv2
from decimal import Decimal
import numpy as np
from pathlib import Path
from robotdataprocess.data_types.Data import ROSMsgLibType
from robotdataprocess.data_types.ImageData.ImageData import ImageData
from robotdataprocess.data_types.ImageData.ImageDataInMemory import ImageDataInMemory
from robotdataprocess.utils.VideoGenerator import VideoGenerator
import tempfile
from test_CameraData_lock import make_fake_ros_importer
from typeguard import TypeCheckError
from types import SimpleNamespace
from typing import Any, Dict, List
import unittest
from unittest import mock

IMPORTER_PATH = 'robotdataprocess.data_types.ImageData.ImageData.ModuleImporter'


def _mono_data(values: List[int], timestamps: List[Decimal]) -> ImageDataInMemory:
    """Build a Mono8 2x3 ImageDataInMemory whose image i is filled with values[i] + its pixel index."""
    images: np.ndarray = np.zeros((len(values), 2, 3), dtype=np.uint8)
    for i, value in enumerate(values):
        images[i] = (np.arange(6, dtype=np.uint8) + value).reshape(2, 3)
    return ImageDataInMemory('cam', timestamps, 2, 3, ImageData.ImageEncoding.Mono8, images)


class _EncodingFlippingImages:
    """Array-like whose first access switches its container's encoding to _32FC1."""

    container: ImageData
    images: np.ndarray

    def __init__(self, container: ImageData, images: np.ndarray) -> None:
        self.container = container
        self.images = images

    def __getitem__(self, idx: int) -> np.ndarray:
        self.container.encoding = ImageData.ImageEncoding._32FC1
        return self.images[idx]


class TestImageDataEncodingLock(unittest.TestCase):
    """Locks ImageEncoding mappings not covered by test_ImageData.py."""

    def test_from_str_all(self):
        """Every encoding string maps to its member; unknown raises."""
        E = ImageData.ImageEncoding
        self.assertIs(E.from_str('ImageEncoding.BGR8'), E.BGR8)
        self.assertIs(E.from_str('ImageEncoding._16UC1'), E._16UC1)
        self.assertIs(E.from_str('ImageEncoding.Mono8'), E.Mono8)
        with self.assertRaisesRegex(NotImplementedError, r"\(ImageEncoding.bgr8\)"):
            E.from_str('ImageEncoding.bgr8')

    def test_from_ros2_str_all(self):
        """ROS strings are case-insensitive for every member."""
        E = ImageData.ImageEncoding
        self.assertIs(E.from_ros2_str('BGR8'), E.BGR8)
        self.assertIs(E.from_ros2_str('16uc1'), E._16UC1)
        self.assertIs(E.from_ros2_str('32FC1'), E._32FC1)
        with self.assertRaises(NotImplementedError):
            E.from_ros2_str('bgra8')

    def test_from_dtype_and_channels_all(self):
        """uint16 single channel maps to _16UC1; ambiguous/unknown combinations raise."""
        E = ImageData.ImageEncoding
        self.assertIs(E.from_dtype_and_channels(np.dtype(np.uint16), 1), E._16UC1)
        self.assertIs(E.from_dtype_and_channels(np.dtype(np.uint8), 1), E.Mono8)
        with self.assertRaisesRegex(NotImplementedError, "can't determine which encoding"):
            E.from_dtype_and_channels(np.dtype(np.uint8), 3)
        with self.assertRaisesRegex(NotImplementedError, "has no corresponding encoding"):
            E.from_dtype_and_channels(np.dtype(np.uint16), 3)

    def test_to_ros2_str_and_dtype_round_trip(self):
        """to_ros2_str/from_ros2_str and to_dtype_and_channels round-trip for every member."""
        E = ImageData.ImageEncoding
        expected: Dict[Any, tuple] = {E.Mono8: ('mono8', np.uint8, 1), E.RGB8: ('rgb8', np.uint8, 3),
                                      E._32FC1: ('32FC1', np.float32, 1), E.BGR8: ('bgr8', np.uint8, 3),
                                      E._16UC1: ('16UC1', np.uint16, 1)}
        for member, (ros_str, dtype, channels) in expected.items():
            self.assertEqual(E.to_ros2_str(member), ros_str)
            self.assertIs(E.from_ros2_str(ros_str), member)
            self.assertEqual(E.to_dtype_and_channels(member), (dtype, channels))


class TestImageDataLock(unittest.TestCase):
    """Locks ImageData behaviour not covered by test_ImageData.py."""

    tmpdir: tempfile.TemporaryDirectory

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    # =============================== Basics ===============================

    def test_invalidate_cache_is_noop(self):
        """Base _invalidate_cache returns None."""
        data = ImageData('cam', [0.0], 1, 1, ImageData.ImageEncoding.Mono8, np.zeros((1, 1, 1), np.uint8))
        self.assertIsNone(ImageData._invalidate_cache(data))

    def test_eq_branches(self):
        """__eq__ checks type, dims, encoding, image count, then each image."""
        ts: List[Decimal] = [Decimal('1.0'), Decimal('2.0')]
        base = _mono_data([10, 20], ts)
        self.assertTrue(base == _mono_data([10, 20], ts))
        self.assertIs(base.__eq__('x'), NotImplemented)

        # Different number of images with matching timestamps
        fewer = _mono_data([10, 20], ts)
        fewer.images = fewer.images[:1]
        self.assertFalse(base == fewer)

        # Only the last image differs in its last pixel
        last_diff = _mono_data([10, 20], ts)
        last_diff.images[1, 1, 2] += 1
        self.assertFalse(base == last_diff)

        # Different height or encoding
        other_dims = _mono_data([10, 20], ts)
        other_dims.height = 3
        self.assertFalse(base == other_dims)
        other_enc = _mono_data([10, 20], ts)
        other_enc.encoding = ImageData.ImageEncoding._16UC1
        self.assertFalse(base == other_enc)

        # Empty data compares equal (image loop is not entered)
        empty_a = ImageDataInMemory('cam', [], 2, 3, ImageData.ImageEncoding.Mono8, np.zeros((0, 2, 3), np.uint8))
        empty_b = ImageDataInMemory('cam', [], 2, 3, ImageData.ImageEncoding.Mono8, np.zeros((0, 2, 3), np.uint8))
        self.assertTrue(empty_a == empty_b)

    def test_base_from_image_files_returns_none(self):
        """The base from_image_files never raises NotImplementedError; typeguard rejects its None return."""
        # NOTE: locks current behaviour; suspected bug: NotImplementedError is constructed but not raised
        with self.assertRaisesRegex(TypeCheckError, r"the return value \(None\)"):
            ImageData.from_image_files(self.tmpdir.name, 'cam')

    # ============================ decode_image_msg ============================

    def test_decode_image_msg_without_step_or_endianness(self):
        """A msg lacking step/is_bigendian is decoded as unpadded little-endian."""
        values = np.array([[1, 258], [65535, 4096]], dtype='<u2')
        msg = SimpleNamespace(encoding='16UC1', height=2, width=2, data=values.tobytes())
        decoded = ImageData.decode_image_msg(msg)
        self.assertEqual(decoded.dtype, np.uint16)
        np.testing.assert_array_equal(decoded, np.array([[1, 258], [65535, 4096]], dtype=np.uint16))

    def test_decode_image_msg_rgb_explicit_dims(self):
        """Explicit encoding/height/width with an RGB padded row reshapes to (H, W, 3)."""
        row0 = [1, 2, 3, 4, 5, 6, 99, 99]
        row1 = [7, 8, 9, 10, 11, 12, 99, 99]
        msg = SimpleNamespace(step=8, data=bytes(row0 + row1))
        decoded = ImageData.decode_image_msg(msg, ImageData.ImageEncoding.RGB8, 2, 2)
        np.testing.assert_array_equal(decoded, np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]],
                                                        dtype=np.uint8))

    # ======================== compressed image decoding ========================

    def test_decode_compressed_simple_format_mono(self):
        """A bare 'png' format with a single-channel payload infers Mono8."""
        image = np.array([[0, 17, 255, 3], [40, 41, 42, 43], [9, 8, 7, 6]], dtype=np.uint8)
        ok, buf = cv2.imencode('.png', image)
        self.assertTrue(ok)
        decoded, encoding = ImageData._decode_compressed_image_msg(SimpleNamespace(format='png', data=buf.tobytes()))
        self.assertIs(encoding, ImageData.ImageEncoding.Mono8)
        np.testing.assert_array_equal(decoded, image)

    def test_decode_compressed_simple_format_four_channels_raises(self):
        """A bare format with a 4-channel payload cannot be inferred."""
        image = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
        ok, buf = cv2.imencode('.png', image)
        self.assertTrue(ok)
        with self.assertRaisesRegex(NotImplementedError, "with 4 channels and format string 'png'"):
            ImageData._decode_compressed_image_msg(SimpleNamespace(format='png', data=buf.tobytes()))

    # ============================== crop_data ==============================

    def test_crop_data_inclusive_bounds_and_open_end(self):
        """crop_data keeps [start, end] inclusive, and everything >= start when end is None."""
        ts: List[Decimal] = [Decimal('1.0'), Decimal('1.5'), Decimal('2.0'), Decimal('2.5'), Decimal('3.0')]
        data = _mono_data([0, 10, 20, 30, 40], ts)
        data.crop_data(Decimal('1.5'), Decimal('2.5'))
        np.testing.assert_array_equal(data.timestamps, np.array([Decimal('1.5'), Decimal('2.0'), Decimal('2.5')]))
        self.assertEqual([int(img[0, 0]) for img in data.images], [10, 20, 30])

        open_end = _mono_data([0, 10, 20, 30, 40], ts)
        open_end.crop_data(Decimal('2.5'))
        np.testing.assert_array_equal(open_end.timestamps, np.array([Decimal('2.5'), Decimal('3.0')]))
        self.assertEqual([int(img[0, 0]) for img in open_end.images], [30, 40])

    # ============================ to_image_files ============================

    def test_to_image_files_unsupported_encoding_raises(self):
        """_32FC1 cannot be exported to PNG."""
        data = ImageData('cam', [0.0], 2, 2, ImageData.ImageEncoding._32FC1, np.zeros((1, 2, 2), np.float32))
        with self.assertRaisesRegex(NotImplementedError, "Only Mono8 and RGB8 encoding"):
            data.to_image_files(Path(self.tmpdir.name) / 'out')

    def test_to_image_files_encoding_changed_mid_export_raises(self):
        """If the encoding changes during export, the defensive branch raises after the first file."""
        data = _mono_data([5, 6], [Decimal('1.25'), Decimal('2.5')])
        data.images = _EncodingFlippingImages(data, data.images)
        out_dir = Path(self.tmpdir.name) / 'flip'
        with self.assertRaisesRegex(Exception, "Should have been caught already!"):
            data.to_image_files(out_dir)
        self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ['1.250000000.png'])

    # ================================ to_mp4 ================================

    def _run_to_mp4(self, data: ImageData, **kwargs: Any) -> tuple:
        """Run to_mp4 with the video writer patched; return (open_video_writer mock, written frames)."""
        frames: List[np.ndarray] = []
        writer = mock.MagicMock()
        writer.write.side_effect = lambda frame: frames.append(np.array(frame))
        with mock.patch.object(VideoGenerator, 'open_video_writer') as open_writer:
            open_writer.return_value.__enter__.return_value = writer
            data.to_mp4(Path(self.tmpdir.name) / 'v.mp4', **kwargs)
        return open_writer, frames

    def test_to_mp4_nearest_frame_selection(self):
        """Each output sample writes the nearest-in-scaled-time source frame, converted to BGR."""
        ts: List[Decimal] = [Decimal('10.0'), Decimal('10.35'), Decimal('10.55'), Decimal('11.15'), Decimal('12.0')]
        data = _mono_data([0, 10, 20, 30, 40], ts)
        open_writer, frames = self._run_to_mp4(data, fps=2.5, video_duration_sec=4.0, max_frame_time_margin_sec=10.0)
        open_writer.assert_called_once_with(Path(self.tmpdir.name) / 'v.mp4', 2.5, (3, 2))

        # Scaled times are [0, 0.7, 1.1, 2.3, 4.0]; samples are 0, 0.4, ..., 3.6
        expected_indices: List[int] = [0, 1, 1, 2, 2, 3, 3, 3, 4, 4]
        self.assertEqual(len(frames), len(expected_indices))
        for frame, idx in zip(frames, expected_indices):
            gray: np.ndarray = data.images[idx]
            self.assertEqual(frame.shape, (2, 3, 3))
            for channel in range(3):
                np.testing.assert_array_equal(frame[:, :, channel], gray)

    def test_to_mp4_rgb_converted_to_bgr_and_min_one_frame(self):
        """RGB frames are channel-swapped and a sub-frame duration still writes one frame."""
        images = np.zeros((2, 1, 2, 3), dtype=np.uint8)
        images[0, 0, 0] = [200, 50, 10]
        images[0, 0, 1] = [1, 2, 3]
        data = ImageDataInMemory('cam', [Decimal('0'), Decimal('1')], 1, 2, ImageData.ImageEncoding.RGB8, images)
        _, frames = self._run_to_mp4(data, fps=1.0, video_duration_sec=0.4)
        self.assertEqual(len(frames), 1)
        np.testing.assert_array_equal(frames[0], np.array([[[10, 50, 200], [3, 2, 1]]], dtype=np.uint8))

    def test_to_mp4_gap_error_message(self):
        """The margin error reports the worst sample time and its gap."""
        ts: List[Decimal] = [Decimal('10.0'), Decimal('10.35'), Decimal('10.55'), Decimal('11.15'), Decimal('12.0')]
        data = _mono_data([0, 10, 20, 30, 40], ts)
        with mock.patch.object(VideoGenerator, 'open_video_writer') as open_writer:
            with self.assertRaisesRegex(ValueError, r"\(0\.1500s\) of output sample at 3\.2000s "
                                                    r"\(nearest is 0\.8000s away\)"):
                data.to_mp4(Path(self.tmpdir.name) / 'v.mp4', fps=2.5, video_duration_sec=4.0,
                            max_frame_time_margin_sec=0.15)
            open_writer.assert_not_called()

    # ============================= ROS conversion =============================

    def test_get_ros_msg_type_rclpy_and_rospy(self):
        """RCLPY and ROSPY import sensor_msgs.msg.Image."""
        with mock.patch(IMPORTER_PATH) as importer:
            importer.get_module_attribute.return_value = 'ImageCls'
            self.assertEqual(ImageData.get_ros_msg_type(ROSMsgLibType.RCLPY), 'ImageCls')
            self.assertEqual(ImageData.get_ros_msg_type(ROSMsgLibType.ROSPY), 'ImageCls')
            self.assertEqual(importer.get_module_attribute.call_args_list,
                             [mock.call('sensor_msgs.msg', 'Image')] * 2)
        self.assertEqual(ImageData.get_ros_msg_type(ROSMsgLibType.ROSBAGS), 'sensor_msgs/msg/Image')

    def test_get_ros_msg_rclpy_and_rospy(self):
        """RCLPY/ROSPY messages carry the stamp split, dims, encoding, step and raw byte list."""
        images = np.array([[[1, 2, 3]], [[513, 1024, 65535]]], dtype=np.uint16)
        data = ImageDataInMemory('depth', [Decimal('3.5'), Decimal('12.000345678')], 1, 3,
                                 ImageData.ImageEncoding._16UC1, images)
        expected_bytes: List[int] = [1, 2, 0, 4, 255, 255]
        with mock.patch(IMPORTER_PATH, make_fake_ros_importer([('sensor_msgs.msg', 'Image')])):
            msg_rclpy = data.get_ros_msg(ROSMsgLibType.RCLPY, 1)
            msg_rospy = data.get_ros_msg(ROSMsgLibType.ROSPY, 0)
        self.assertEqual(msg_rclpy.header.stamp, ('rclpy_stamp', 12, 345678))
        self.assertEqual(msg_rospy.header.stamp, ('rospy_stamp', 3, 500000000))
        for msg in (msg_rclpy, msg_rospy):
            self.assertEqual(msg.header.frame_id, 'depth')
            self.assertEqual((msg.height, msg.width, msg.encoding, msg.is_bigendian, msg.step),
                             (1, 3, '16UC1', 0, 6))
        self.assertEqual(msg_rclpy.data, expected_bytes)
        self.assertEqual(msg_rospy.data, [1, 0, 2, 0, 3, 0])
import cv2
from decimal import Decimal
import numpy as np
from pathlib import Path
from robotdataprocess.data_types.Data import ROSMsgLibType
from robotdataprocess.data_types.ImageData.ImageData import ImageData
from robotdataprocess.data_types.ImageData.ImageDataInMemory import ImageDataInMemory
from robotdataprocess.utils.VideoGenerator import VideoGenerator
import tempfile
from test_CameraData_lock import make_fake_ros_importer
from typeguard import TypeCheckError
from types import SimpleNamespace
from typing import Any, Dict, List
import unittest
from unittest import mock

IMPORTER_PATH = 'robotdataprocess.data_types.ImageData.ImageData.ModuleImporter'


def _mono_data(values: List[int], timestamps: List[Decimal]) -> ImageDataInMemory:
    """Build a Mono8 2x3 ImageDataInMemory whose image i is filled with values[i] + its pixel index."""
    images: np.ndarray = np.zeros((len(values), 2, 3), dtype=np.uint8)
    for i, value in enumerate(values):
        images[i] = (np.arange(6, dtype=np.uint8) + value).reshape(2, 3)
    return ImageDataInMemory('cam', timestamps, 2, 3, ImageData.ImageEncoding.Mono8, images)


class _EncodingFlippingImages:
    """Array-like whose first access switches its container's encoding to _32FC1."""

    container: ImageData
    images: np.ndarray

    def __init__(self, container: ImageData, images: np.ndarray) -> None:
        self.container = container
        self.images = images

    def __getitem__(self, idx: int) -> np.ndarray:
        self.container.encoding = ImageData.ImageEncoding._32FC1
        return self.images[idx]


class TestImageDataEncodingLock(unittest.TestCase):
    """Locks ImageEncoding mappings not covered by test_ImageData.py."""

    def test_from_str_all(self):
        """Every encoding string maps to its member; unknown raises."""
        E = ImageData.ImageEncoding
        self.assertIs(E.from_str('ImageEncoding.BGR8'), E.BGR8)
        self.assertIs(E.from_str('ImageEncoding._16UC1'), E._16UC1)
        self.assertIs(E.from_str('ImageEncoding.Mono8'), E.Mono8)
        with self.assertRaisesRegex(NotImplementedError, r"\(ImageEncoding.bgr8\)"):
            E.from_str('ImageEncoding.bgr8')

    def test_from_ros2_str_all(self):
        """ROS strings are case-insensitive for every member."""
        E = ImageData.ImageEncoding
        self.assertIs(E.from_ros2_str('BGR8'), E.BGR8)
        self.assertIs(E.from_ros2_str('16uc1'), E._16UC1)
        self.assertIs(E.from_ros2_str('32FC1'), E._32FC1)
        with self.assertRaises(NotImplementedError):
            E.from_ros2_str('bgra8')

    def test_from_dtype_and_channels_all(self):
        """uint16 single channel maps to _16UC1; ambiguous/unknown combinations raise."""
        E = ImageData.ImageEncoding
        self.assertIs(E.from_dtype_and_channels(np.dtype(np.uint16), 1), E._16UC1)
        self.assertIs(E.from_dtype_and_channels(np.dtype(np.uint8), 1), E.Mono8)
        with self.assertRaisesRegex(NotImplementedError, "can't determine which encoding"):
            E.from_dtype_and_channels(np.dtype(np.uint8), 3)
        with self.assertRaisesRegex(NotImplementedError, "has no corresponding encoding"):
            E.from_dtype_and_channels(np.dtype(np.uint16), 3)

    def test_to_ros2_str_and_dtype_round_trip(self):
        """to_ros2_str/from_ros2_str and to_dtype_and_channels round-trip for every member."""
        E = ImageData.ImageEncoding
        expected: Dict[Any, tuple] = {E.Mono8: ('mono8', np.uint8, 1), E.RGB8: ('rgb8', np.uint8, 3),
                                      E._32FC1: ('32FC1', np.float32, 1), E.BGR8: ('bgr8', np.uint8, 3),
                                      E._16UC1: ('16UC1', np.uint16, 1)}
        for member, (ros_str, dtype, channels) in expected.items():
            self.assertEqual(E.to_ros2_str(member), ros_str)
            self.assertIs(E.from_ros2_str(ros_str), member)
            self.assertEqual(E.to_dtype_and_channels(member), (dtype, channels))


class TestImageDataLock(unittest.TestCase):
    """Locks ImageData behaviour not covered by test_ImageData.py."""

    tmpdir: tempfile.TemporaryDirectory

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    # =============================== Basics ===============================

    def test_invalidate_cache_is_noop(self):
        """Base _invalidate_cache returns None."""
        data = ImageData('cam', [0.0], 1, 1, ImageData.ImageEncoding.Mono8, np.zeros((1, 1, 1), np.uint8))
        self.assertIsNone(ImageData._invalidate_cache(data))

    def test_eq_branches(self):
        """__eq__ checks type, dims, encoding, image count, then each image."""
        ts: List[Decimal] = [Decimal('1.0'), Decimal('2.0')]
        base = _mono_data([10, 20], ts)
        self.assertTrue(base == _mono_data([10, 20], ts))
        self.assertIs(base.__eq__('x'), NotImplemented)

        # Different number of images with matching timestamps
        fewer = _mono_data([10, 20], ts)
        fewer.images = fewer.images[:1]
        self.assertFalse(base == fewer)

        # Only the last image differs in its last pixel
        last_diff = _mono_data([10, 20], ts)
        last_diff.images[1, 1, 2] += 1
        self.assertFalse(base == last_diff)

        # Different height or encoding
        other_dims = _mono_data([10, 20], ts)
        other_dims.height = 3
        self.assertFalse(base == other_dims)
        other_enc = _mono_data([10, 20], ts)
        other_enc.encoding = ImageData.ImageEncoding._16UC1
        self.assertFalse(base == other_enc)

        # Empty data compares equal (image loop is not entered)
        empty_a = ImageDataInMemory('cam', [], 2, 3, ImageData.ImageEncoding.Mono8, np.zeros((0, 2, 3), np.uint8))
        empty_b = ImageDataInMemory('cam', [], 2, 3, ImageData.ImageEncoding.Mono8, np.zeros((0, 2, 3), np.uint8))
        self.assertTrue(empty_a == empty_b)

    def test_base_from_image_files_returns_none(self):
        """The base from_image_files never raises NotImplementedError; typeguard rejects its None return."""
        # NOTE: locks current behaviour; suspected bug: NotImplementedError is constructed but not raised
        with self.assertRaisesRegex(TypeCheckError, r"the return value \(None\)"):
            ImageData.from_image_files(self.tmpdir.name, 'cam')

    # ============================ decode_image_msg ============================

    def test_decode_image_msg_without_step_or_endianness(self):
        """A msg lacking step/is_bigendian is decoded as unpadded little-endian."""
        values = np.array([[1, 258], [65535, 4096]], dtype='<u2')
        msg = SimpleNamespace(encoding='16UC1', height=2, width=2, data=values.tobytes())
        decoded = ImageData.decode_image_msg(msg)
        self.assertEqual(decoded.dtype, np.uint16)
        np.testing.assert_array_equal(decoded, np.array([[1, 258], [65535, 4096]], dtype=np.uint16))

    def test_decode_image_msg_rgb_explicit_dims(self):
        """Explicit encoding/height/width with an RGB padded row reshapes to (H, W, 3)."""
        row0 = [1, 2, 3, 4, 5, 6, 99, 99]
        row1 = [7, 8, 9, 10, 11, 12, 99, 99]
        msg = SimpleNamespace(step=8, data=bytes(row0 + row1))
        decoded = ImageData.decode_image_msg(msg, ImageData.ImageEncoding.RGB8, 2, 2)
        np.testing.assert_array_equal(decoded, np.array([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]],
                                                        dtype=np.uint8))

    # ======================== compressed image decoding ========================

    def test_decode_compressed_simple_format_mono(self):
        """A bare 'png' format with a single-channel payload infers Mono8."""
        image = np.array([[0, 17, 255, 3], [40, 41, 42, 43], [9, 8, 7, 6]], dtype=np.uint8)
        ok, buf = cv2.imencode('.png', image)
        self.assertTrue(ok)
        decoded, encoding = ImageData._decode_compressed_image_msg(SimpleNamespace(format='png', data=buf.tobytes()))
        self.assertIs(encoding, ImageData.ImageEncoding.Mono8)
        np.testing.assert_array_equal(decoded, image)

    def test_decode_compressed_simple_format_four_channels_raises(self):
        """A bare format with a 4-channel payload cannot be inferred."""
        image = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
        ok, buf = cv2.imencode('.png', image)
        self.assertTrue(ok)
        with self.assertRaisesRegex(NotImplementedError, "with 4 channels and format string 'png'"):
            ImageData._decode_compressed_image_msg(SimpleNamespace(format='png', data=buf.tobytes()))

    # ============================== crop_data ==============================

    def test_crop_data_inclusive_bounds_and_open_end(self):
        """crop_data keeps [start, end] inclusive, and everything >= start when end is None."""
        ts: List[Decimal] = [Decimal('1.0'), Decimal('1.5'), Decimal('2.0'), Decimal('2.5'), Decimal('3.0')]
        data = _mono_data([0, 10, 20, 30, 40], ts)
        data.crop_data(Decimal('1.5'), Decimal('2.5'))
        np.testing.assert_array_equal(data.timestamps, np.array([Decimal('1.5'), Decimal('2.0'), Decimal('2.5')]))
        self.assertEqual([int(img[0, 0]) for img in data.images], [10, 20, 30])

        open_end = _mono_data([0, 10, 20, 30, 40], ts)
        open_end.crop_data(Decimal('2.5'))
        np.testing.assert_array_equal(open_end.timestamps, np.array([Decimal('2.5'), Decimal('3.0')]))
        self.assertEqual([int(img[0, 0]) for img in open_end.images], [30, 40])

    # ============================ to_image_files ============================

    def test_to_image_files_unsupported_encoding_raises(self):
        """_32FC1 cannot be exported to PNG."""
        data = ImageData('cam', [0.0], 2, 2, ImageData.ImageEncoding._32FC1, np.zeros((1, 2, 2), np.float32))
        with self.assertRaisesRegex(NotImplementedError, "Only Mono8 and RGB8 encoding"):
            data.to_image_files(Path(self.tmpdir.name) / 'out')

    def test_to_image_files_encoding_changed_mid_export_raises(self):
        """If the encoding changes during export, the defensive branch raises after the first file."""
        data = _mono_data([5, 6], [Decimal('1.25'), Decimal('2.5')])
        data.images = _EncodingFlippingImages(data, data.images)
        out_dir = Path(self.tmpdir.name) / 'flip'
        with self.assertRaisesRegex(Exception, "Should have been caught already!"):
            data.to_image_files(out_dir)
        self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ['1.250000000.png'])

    # ================================ to_mp4 ================================

    def _run_to_mp4(self, data: ImageData, **kwargs: Any) -> tuple:
        """Run to_mp4 with the video writer patched; return (open_video_writer mock, written frames)."""
        frames: List[np.ndarray] = []
        writer = mock.MagicMock()
        writer.write.side_effect = lambda frame: frames.append(np.array(frame))
        with mock.patch.object(VideoGenerator, 'open_video_writer') as open_writer:
            open_writer.return_value.__enter__.return_value = writer
            data.to_mp4(Path(self.tmpdir.name) / 'v.mp4', **kwargs)
        return open_writer, frames

    def test_to_mp4_nearest_frame_selection(self):
        """Each output sample writes the nearest-in-scaled-time source frame, converted to BGR."""
        ts: List[Decimal] = [Decimal('10.0'), Decimal('10.35'), Decimal('10.55'), Decimal('11.15'), Decimal('12.0')]
        data = _mono_data([0, 10, 20, 30, 40], ts)
        open_writer, frames = self._run_to_mp4(data, fps=2.5, video_duration_sec=4.0, max_frame_time_margin_sec=10.0)
        open_writer.assert_called_once_with(Path(self.tmpdir.name) / 'v.mp4', 2.5, (3, 2))

        # Scaled times are [0, 0.7, 1.1, 2.3, 4.0]; samples are 0, 0.4, ..., 3.6
        expected_indices: List[int] = [0, 1, 1, 2, 2, 3, 3, 3, 4, 4]
        self.assertEqual(len(frames), len(expected_indices))
        for frame, idx in zip(frames, expected_indices):
            gray: np.ndarray = data.images[idx]
            self.assertEqual(frame.shape, (2, 3, 3))
            for channel in range(3):
                np.testing.assert_array_equal(frame[:, :, channel], gray)

    def test_to_mp4_rgb_converted_to_bgr_and_min_one_frame(self):
        """RGB frames are channel-swapped and a sub-frame duration still writes one frame."""
        images = np.zeros((2, 1, 2, 3), dtype=np.uint8)
        images[0, 0, 0] = [200, 50, 10]
        images[0, 0, 1] = [1, 2, 3]
        data = ImageDataInMemory('cam', [Decimal('0'), Decimal('1')], 1, 2, ImageData.ImageEncoding.RGB8, images)
        _, frames = self._run_to_mp4(data, fps=1.0, video_duration_sec=0.4)
        self.assertEqual(len(frames), 1)
        np.testing.assert_array_equal(frames[0], np.array([[[10, 50, 200], [3, 2, 1]]], dtype=np.uint8))

    def test_to_mp4_gap_error_message(self):
        """The margin error reports the worst sample time and its gap."""
        ts: List[Decimal] = [Decimal('10.0'), Decimal('10.35'), Decimal('10.55'), Decimal('11.15'), Decimal('12.0')]
        data = _mono_data([0, 10, 20, 30, 40], ts)
        with mock.patch.object(VideoGenerator, 'open_video_writer') as open_writer:
            with self.assertRaisesRegex(ValueError, r"\(0\.1500s\) of output sample at 3\.2000s "
                                                    r"\(nearest is 0\.8000s away\)"):
                data.to_mp4(Path(self.tmpdir.name) / 'v.mp4', fps=2.5, video_duration_sec=4.0,
                            max_frame_time_margin_sec=0.15)
            open_writer.assert_not_called()

    # ============================= ROS conversion =============================

    def test_get_ros_msg_type_rclpy_and_rospy(self):
        """RCLPY and ROSPY import sensor_msgs.msg.Image."""
        with mock.patch(IMPORTER_PATH) as importer:
            importer.get_module_attribute.return_value = 'ImageCls'
            self.assertEqual(ImageData.get_ros_msg_type(ROSMsgLibType.RCLPY), 'ImageCls')
            self.assertEqual(ImageData.get_ros_msg_type(ROSMsgLibType.ROSPY), 'ImageCls')
            self.assertEqual(importer.get_module_attribute.call_args_list,
                             [mock.call('sensor_msgs.msg', 'Image')] * 2)
        self.assertEqual(ImageData.get_ros_msg_type(ROSMsgLibType.ROSBAGS), 'sensor_msgs/msg/Image')

    def test_get_ros_msg_rclpy_and_rospy(self):
        """RCLPY/ROSPY messages carry the stamp split, dims, encoding, step and raw byte list."""
        images = np.array([[[1, 2, 3]], [[513, 1024, 65535]]], dtype=np.uint16)
        data = ImageDataInMemory('depth', [Decimal('3.5'), Decimal('12.000345678')], 1, 3,
                                 ImageData.ImageEncoding._16UC1, images)
        expected_bytes: List[int] = [1, 2, 0, 4, 255, 255]
        with mock.patch(IMPORTER_PATH, make_fake_ros_importer([('sensor_msgs.msg', 'Image')])):
            msg_rclpy = data.get_ros_msg(ROSMsgLibType.RCLPY, 1)
            msg_rospy = data.get_ros_msg(ROSMsgLibType.ROSPY, 0)
        self.assertEqual(msg_rclpy.header.stamp, ('rclpy_stamp', 12, 345678))
        self.assertEqual(msg_rospy.header.stamp, ('rospy_stamp', 3, 500000000))
        for msg in (msg_rclpy, msg_rospy):
            self.assertEqual(msg.header.frame_id, 'depth')
            self.assertEqual((msg.height, msg.width, msg.encoding, msg.is_bigendian, msg.step),
                             (1, 3, '16UC1', 0, 6))
        self.assertEqual(msg_rclpy.data, expected_bytes)
        self.assertEqual(msg_rospy.data, [1, 0, 2, 0, 3, 0])


    # ======================== mutation-hardening tests ========================

    def test_decode_image_msg_step_errors_messages(self):
        """A step one element too narrow, or not a whole number of items, raises with a pinned message."""
        narrow = SimpleNamespace(encoding='mono8', height=2, width=4, step=3, data=bytes(6))
        with self.assertRaisesRegex(ValueError, r"Image step 3 is too narrow to hold one row of 4 pixels \(1 bytes each\)\."):
            ImageData.decode_image_msg(narrow)
        exact = SimpleNamespace(encoding='mono8', height=2, width=4, step=4, data=bytes(range(8)))
        np.testing.assert_array_equal(ImageData.decode_image_msg(exact), np.arange(8, dtype=np.uint8).reshape(2, 4))
        odd = SimpleNamespace(encoding='16UC1', height=1, width=2, step=5, data=bytes(5))
        with self.assertRaisesRegex(ValueError, r"Image step 5 is not a multiple of the .*uint16.* itemsize 2\."):
            ImageData.decode_image_msg(odd)

    def test_to_npy_times_dtype_and_value(self):
        """to_npy writes float128 times; a large epoch stamp passes through float64 precision."""
        # NOTE: locks current behaviour; suspected bug: Decimal -> float128 goes via float64, losing nanoseconds
        data = _mono_data([1, 2], [Decimal('1700000000.123456789'), Decimal('1700000001.5')])
        data.frame_id = 'ns:cam'
        out_dir = Path(self.tmpdir.name) / 'npy'
        data.to_npy(out_dir)
        times: np.ndarray = np.load(out_dir / 'times.npy')
        self.assertEqual(times.dtype, np.float128)
        self.assertEqual(times[0], np.float128(1700000000.123456789))
        self.assertEqual(times[1], np.float128('1700000001.5'))

        # A frame_id containing a colon survives the attributes.txt round trip
        loaded = ImageDataInMemory.from_npy(out_dir)
        self.assertEqual(loaded.frame_id, 'ns:cam')
        np.testing.assert_array_equal(np.asarray(loaded.images), data.images)

    def test_to_mp4_rounds_frame_count(self):
        """round(fps * duration) frames are written: 10 fps * 0.29 s gives 3 frames, not 2."""
        data = _mono_data([0, 10], [Decimal('0'), Decimal('1')])
        _, frames = self._run_to_mp4(data, fps=10.0, video_duration_sec=0.29)
        self.assertEqual(len(frames), 3)

    def test_to_mp4_gap_equal_to_margin_is_accepted(self):
        """A gap exactly equal to the margin does not raise (strict > comparison)."""
        data = _mono_data([0, 10], [Decimal('0'), Decimal('1')])
        _, frames = self._run_to_mp4(data, fps=2.0, video_duration_sec=1.0, max_frame_time_margin_sec=0.5)

        # Samples 0.0 and 0.5; the tie at 0.5 resolves to the earlier frame
        self.assertEqual(len(frames), 2)
        np.testing.assert_array_equal(frames[1][:, :, 0], data.images[0])


if __name__ == "__main__":
    unittest.main()

    unittest.main()
