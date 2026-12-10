from decimal import Decimal
import numpy as np
import os
from pathlib import Path
from PIL import Image
from robotdataprocess.data_types.CameraData import CameraData
from robotdataprocess.data_types.ImageData.ImageData import ImageData
from robotdataprocess.data_types.ImageData.ImageDataOnDisk import BagLazyImageArray, ImageDataOnDisk, LazyImageArray
from rosbags.rosbag1 import Reader as Reader1
from rosbags.rosbag1 import Writer as Writer1
from rosbags.typesys import Stores, get_typestore
import struct
import tempfile
from test_CameraData_lock import EQUI_D0, EQUI_D1, make_kalibr_stereo_dict, RADTAN_D0, RADTAN_D1
from typing import Dict, List, Tuple
import unittest
from unittest import mock
import yaml

GOLDEN_PATH = Path(__file__).parent / 'files' / 'sensor_lock' / 'undistort_golden.npz'


def make_pattern(offset: int) -> np.ndarray:
    """Deterministic asymmetric 48x64 Mono8 test image."""
    rows, cols = np.mgrid[0:48, 0:64]
    return ((rows * 7 + cols * 13 + (rows * cols) % 11 + offset) % 256).astype(np.uint8)


def write_png_folder(folder: Path, images: List[np.ndarray], names: List[str]) -> None:
    """Save each image as ``<name>.png`` (Mono8 or RGB8) into ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    for image, name in zip(images, names):
        Image.fromarray(image).save(folder / f'{name}.png')


def write_ros1_mono_bag(bag_path: Path, topic: str, images: List[np.ndarray],
                        stamps: List[Tuple[int, int]], rec_ns: List[int]) -> None:
    """Write a ROS1 bag of mono8 Images with explicit header stamps and recording times."""
    typestore = get_typestore(Stores.ROS1_NOETIC)
    ImageMsg = typestore.types['sensor_msgs/msg/Image']
    Header = typestore.types['std_msgs/msg/Header']
    Time = typestore.types['builtin_interfaces/msg/Time']
    with Writer1(bag_path) as writer:
        conn = writer.add_connection(topic, ImageMsg.__msgtype__, typestore=typestore)
        for i, image in enumerate(images):
            msg = ImageMsg(Header(seq=i, stamp=Time(sec=stamps[i][0], nanosec=stamps[i][1]), frame_id='bag_cam'),
                           height=image.shape[0], width=image.shape[1], encoding='mono8', is_bigendian=0,
                           step=image.shape[1], data=image.flatten())
            writer.write(conn, rec_ns[i], typestore.serialize_ros1(msg, ImageMsg.__msgtype__))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestImageDataOnDiskLock(unittest.TestCase):
    """Locks ImageDataOnDisk behaviour not covered by test_ImageDataOnDisk.py."""

    tmpdir: tempfile.TemporaryDirectory
    tmp: Path
    golden: Dict[str, np.ndarray]

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.golden = dict(np.load(GOLDEN_PATH))

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _mono_on_disk(self, subfolder: str, offsets: List[int], names: List[str]) -> ImageDataOnDisk:
        """Write pattern PNGs with the given offsets and load them lazily."""
        images: List[np.ndarray] = []
        for offset in offsets:
            images.append(make_pattern(offset))
        write_png_folder(self.tmp / subfolder, images, names)
        return ImageDataOnDisk.from_image_files(self.tmp / subfolder, 'cam')

    def _small_bag(self) -> ImageDataOnDisk:
        """A 3-message 2x3 mono ROS1 bag, recorded out of header-stamp order."""
        images: List[np.ndarray] = [np.arange(6, dtype=np.uint8).reshape(2, 3) + 10 * k for k in range(3)]
        stamps: List[Tuple[int, int]] = [(5, 250000000), (4, 0), (6, 7)]
        write_ros1_mono_bag(self.tmp / 'b.bag', '/img', images, stamps, [100, 200, 300])
        return ImageDataOnDisk.from_ros1_bag(self.tmp / 'b.bag', '/img')

    # ============================ LazyImageArray ============================

    def test_lazy_array_unsupported_suffix_and_mono_shape(self):
        """Non png/npy paths raise on access; Mono8 shape has no channel axis."""
        data = ImageDataOnDisk('c', [Decimal('1'), Decimal('2')], 48, 64, ImageData.ImageEncoding.Mono8,
                               [self.tmp / 'a.jpg', self.tmp / 'b.png'])
        self.assertIsInstance(data.images, LazyImageArray)
        self.assertEqual(data.images.shape, (2, 48, 64))
        with self.assertRaisesRegex(NotImplementedError, r"Unsupported file format \.jpg"):
            data.images[0]

    def test_invalidate_cache_is_noop(self):
        """_invalidate_cache returns None."""
        data = ImageDataOnDisk('c', [Decimal('1')], 1, 1, ImageData.ImageEncoding.Mono8, [self.tmp / 'a.png'])
        self.assertIsNone(data._invalidate_cache())

    # =========================== BagLazyImageArray ===========================

    def test_bag_lazy_array_time_lookup_and_slicing(self):
        """Images are sorted by header stamp and fetched by it; slices/len/shape/dtype follow."""
        data = self._small_bag()
        np.testing.assert_array_equal(data.timestamps,
                                      np.array([Decimal('4'), Decimal('5.25'), Decimal('6.000000007')]))
        base = np.arange(6, dtype=np.uint8).reshape(2, 3)
        np.testing.assert_array_equal(data.images[0], base + 10)
        np.testing.assert_array_equal(data.images[1], base)
        np.testing.assert_array_equal(data.images[2], base + 20)
        self.assertEqual(len(data.images), 3)
        self.assertEqual(data.images.shape, (3, 2, 3))
        self.assertIs(data.images.dtype, np.uint8)

        sliced = data.images[1:]
        self.assertIsInstance(sliced, BagLazyImageArray)
        self.assertEqual(len(sliced), 2)
        np.testing.assert_array_equal(sliced[0], base)
        np.testing.assert_array_equal(sliced[1], base + 20)
        with self.assertRaisesRegex(RuntimeError, "read-only"):
            data.images[0] = base

        # Multi-channel shape keeps the channel count
        data.encoding = ImageData.ImageEncoding.RGB8
        self.assertEqual(data.images.shape, (3, 2, 3, 3))

    def test_bag_lazy_array_skips_same_recording_time_mismatch(self):
        """Two messages recorded at the same time are disambiguated by header stamp."""
        first = np.full((2, 2), 11, dtype=np.uint8)
        second = np.full((2, 2), 22, dtype=np.uint8)
        write_ros1_mono_bag(self.tmp / 's.bag', '/img', [first, second], [(3, 0), (2, 0)], [500, 500])
        data = ImageDataOnDisk.from_ros1_bag(self.tmp / 's.bag', '/img')
        np.testing.assert_array_equal(data.timestamps, np.array([Decimal('2'), Decimal('3')]))
        np.testing.assert_array_equal(data.images[1], first)
        np.testing.assert_array_equal(data.images[0], second)

    def test_bag_lazy_array_missing_message_raises(self):
        """A stale recording-time index raises RuntimeError naming the timestamp."""
        data = self._small_bag()
        data.images._header_to_rec_ns[5250000000] = 150
        with self.assertRaisesRegex(RuntimeError, "No message at timestamp 5.250000000 found in bag."):
            data.images[1]

    def test_bag_lazy_array_close_foreign_pid_does_not_close(self):
        """close() only closes a reader opened by this pid, but always drops it."""
        data = self._small_bag()
        array: BagLazyImageArray = data.images
        fake_reader = mock.MagicMock()
        array._reader = fake_reader
        array._reader_pid = os.getpid() + 1
        array.close()
        fake_reader.close.assert_not_called()
        self.assertIsNone(array._reader)
        self.assertIsNone(array._reader_pid)

        # Same pid closes
        own_reader = mock.MagicMock()
        array._reader = own_reader
        array._reader_pid = os.getpid()
        array.close()
        own_reader.close.assert_called_once_with()

    def test_from_bag_stamp_layout_mismatch_raises(self):
        """A header stamp struct that disagrees with the deserialised stamp raises ValueError."""
        self._small_bag()
        deserialize = get_typestore(Stores.ROS1_NOETIC).deserialize_ros1
        with self.assertRaisesRegex(ValueError, r"aren't laid out as '>II' at byte offset 4"):
            ImageDataOnDisk._from_bag(self.tmp / 'b.bag', '/img', Reader1, deserialize, struct.Struct('>II'))

    # ============================ from_* loaders ============================

    def test_from_npy_files_sorted_numerically(self):
        """npy files are ordered by numeric timestamp and loaded lazily."""
        for name, value in (('100.0', 3.0), ('9.5', 1.0), ('10.25', 2.0)):
            np.save(self.tmp / f'{name}.npy', np.full((2, 2), value, dtype=np.float32))
        data = ImageDataOnDisk.from_npy_files(self.tmp, 'd')
        np.testing.assert_array_equal(data.timestamps, np.array([Decimal('9.5'), Decimal('10.25'), Decimal('100.0')]))
        self.assertEqual([float(data.images[i][0, 0]) for i in range(3)], [1.0, 2.0, 3.0])

    def test_from_npy_files_rejects_other_encodings(self):
        """3-channel float32 and Mono8 npy files raise NotImplementedError."""
        np.save(self.tmp / '1.0.npy', np.zeros((2, 2, 3), dtype=np.float32))
        with self.assertRaisesRegex(NotImplementedError, "w/ 3 channel"):
            ImageDataOnDisk.from_npy_files(self.tmp, 'd')
        np.save(self.tmp / '1.0.npy', np.zeros((2, 2), dtype=np.uint8))
        with self.assertRaisesRegex(NotImplementedError, "not ImageEncoding.Mono8"):
            ImageDataOnDisk.from_npy_files(self.tmp, 'd')

    def test_from_image_files_unsupported_encoding_raises(self):
        """An encoding other than RGB8/Mono8 raises (reachable only by patching from_pillow_str)."""
        write_png_folder(self.tmp, [np.zeros((2, 2), np.uint8)], ['1.0'])
        with mock.patch.object(ImageData.ImageEncoding, 'from_pillow_str', return_value=ImageData.ImageEncoding._32FC1):
            with self.assertRaisesRegex(NotImplementedError, "Unsupported encoding ImageEncoding._32FC1"):
                ImageDataOnDisk.from_image_files(self.tmp, 'c')

    # ======================= crop_images_to_LiDAR_FOV =======================

    def test_crop_to_lidar_fov_hand_computed_rows(self):
        """Rows floor(cy - fy tan(max)) .. ceil(cy - fy tan(min)) are kept and cy is shifted."""
        data = self._mono_on_disk('crop', [0], ['1.0'])
        cam = CameraData.from_user_mono('cam', 64, 48, 61.5, 60.25, 31.75, 23.5)
        data.crop_images_to_LiDAR_FOV((-10.0, 5.0), cam)

        # 23.5 - 60.25*tan(5deg) = 18.229 -> 18; 23.5 + 60.25*tan(10deg) = 34.124 -> 35
        self.assertEqual((data.height, cam.height), (17, 17))
        self.assertEqual((cam.K[1, 2], cam.P[1, 2]), (5.5, 5.5))
        np.testing.assert_array_equal(data.images[0], make_pattern(0)[18:35, :])

    def test_crop_to_lidar_fov_non_intersecting_raises(self):
        """A LiDAR FOV entirely above the image raises ValueError."""
        data = self._mono_on_disk('crop', [0], ['1.0'])
        cam = CameraData.from_user_mono('cam', 64, 48, 61.5, 60.25, 31.75, 23.5)
        with self.assertRaisesRegex(ValueError, r"does not intersect the image's vertical extent \(height=48"):
            data.crop_images_to_LiDAR_FOV((80.0, 89.0), cam)

    def test_ensure_matching_image_shape_height_mismatch_raises(self):
        """A height-only mismatch raises with both sizes in the message."""
        data = self._mono_on_disk('crop', [0], ['1.0'])
        cam = CameraData.from_user_mono('cam', 64, 47, 61.5, 60.25, 31.75, 23.5)
        with self.assertRaisesRegex(ValueError, r"\(64x47\) do not match this ImageDataOnDisk's \(64x48\)"):
            data._ensure_matching_image_shape(cam)

    # ============================== Undistortion ==============================

    def test_build_undistort_map_equidistant_and_unsupported(self):
        """EQUIDISTANT builds fisheye maps of image size; other models raise."""
        K = np.array([[61.5, 0.0, 31.75], [0.0, 60.25, 23.5], [0.0, 0.0, 1.0]])
        map1, map2 = ImageDataOnDisk._build_undistort_map(K, np.array(EQUI_D0), np.eye(3), K, (64, 48),
                                                          CameraData.DistortionModel.EQUIDISTANT)
        self.assertEqual((map1.shape, map2.shape), ((48, 64), (48, 64)))
        np.testing.assert_array_equal(map1, self.golden['equi_map1'])
        np.testing.assert_array_equal(map2, self.golden['equi_map2'])

        # Independent check: with zero distortion, source = c + f * x * atan(r) / r (equidistant projection)
        id1, id2 = ImageDataOnDisk._build_undistort_map(K, np.zeros(4), np.eye(3), K, (64, 48),
                                                        CameraData.DistortionModel.EQUIDISTANT)
        cols, rows = np.meshgrid(np.arange(64, dtype=np.float64), np.arange(48, dtype=np.float64))
        x: np.ndarray = (cols - 31.75) / 61.5
        y: np.ndarray = (rows - 23.5) / 60.25
        r: np.ndarray = np.sqrt(x ** 2 + y ** 2)
        scale: np.ndarray = np.arctan(r) / r
        np.testing.assert_allclose(id1, 31.75 + 61.5 * x * scale, atol=1e-3)
        np.testing.assert_allclose(id2, 23.5 + 60.25 * y * scale, atol=1e-3)
        fake_model = mock.MagicMock(spec=CameraData.DistortionModel)
        with self.assertRaisesRegex(NotImplementedError, "Undistortion does not support distortion model"):
            ImageDataOnDisk._build_undistort_map(K, np.zeros(5), np.eye(3), K, (64, 48), fake_model)

    def test_undistort_imagery_mono_identity(self):
        """Zero distortion with P == K leaves pixels unchanged."""
        data = self._mono_on_disk('mono_id', [0, 5], ['1.0', '2.0'])
        cam = CameraData.from_user_mono('cam', 64, 48, 61.5, 60.25, 31.75, 23.5)
        data.undistort_imagery_mono(cam)
        np.testing.assert_array_equal(data.images[0], make_pattern(0))
        np.testing.assert_array_equal(data.images[1], make_pattern(5))

    def test_undistort_imagery_mono_distorted(self):
        """A distorted camera remaps pixels (golden) and updates K to P's intrinsics and D to zeros."""
        data = self._mono_on_disk('mono', [0], ['1.0'])
        cam = CameraData.from_user_mono('cam', 64, 48, 61.5, 60.25, 31.75, 23.5,
                                        D=[-0.12, 0.05, 0.001, -0.002, 0.01], alpha=0.25)
        P_before = cam.P.copy()
        data.undistort_imagery_mono(cam)
        np.testing.assert_array_equal(data.images[0], self.golden['mono_undistorted'])
        np.testing.assert_array_equal(cam.K, P_before[:3, :3])
        np.testing.assert_array_equal(cam.D, np.zeros(5))
        np.testing.assert_array_equal(cam.P, P_before)
        np.testing.assert_array_equal(cam.R, np.eye(3))
        self.assertFalse(np.array_equal(data.images[0], make_pattern(0)))

    def test_undistort_imagery_mono_dimension_mismatch_raises(self):
        """A camera of a different width raises before any transform is added."""
        data = self._mono_on_disk('mono', [0], ['1.0'])
        cam = CameraData.from_user_mono('cam', 63, 48, 61.5, 60.25, 31.75, 23.5)
        with self.assertRaises(ValueError):
            data.undistort_imagery_mono(cam)
        self.assertEqual(data.images.transformations, [])

    def _stereo_cameras(self, model: str, d0: List[float], d1: List[float]) -> Tuple[CameraData, CameraData]:
        """Load a kalibr stereo pair (64x48) from a temp YAML."""
        path = self.tmp / f'{model}.yaml'
        path.write_text(yaml.safe_dump(make_kalibr_stereo_dict(model, d0, d1)))
        return CameraData.from_kalibr_stereo(path, alpha=0.5)

    def _stereo_images(self, prefix: str, right_count: int = 2) -> Tuple[ImageDataOnDisk, ImageDataOnDisk]:
        """Two-frame left and right_count-frame right pattern image sets in fresh ``prefix`` folders."""
        left = self._mono_on_disk(prefix + '_left', [0, 3], ['1.0', '2.0'])
        right_offsets: List[int] = [100, 103, 106][:right_count]
        right_names: List[str] = ['1.0', '2.0', '3.0'][:right_count]
        right = self._mono_on_disk(prefix + '_right', right_offsets, right_names)
        return left, right

    def test_undistort_imagery_stereo(self):
        """Both cameras are rectified: pixels golden, K = P[:3,:3], R = I, D zeroed, P unchanged."""
        for model, d0, d1, key in (('radial-tangential', RADTAN_D0, RADTAN_D1, 'radtan'),
                                   ('equidistant', EQUI_D0, EQUI_D1, 'equi')):
            cam_left, cam_right = self._stereo_cameras(model, d0, d1)
            cam_right.timeshift_cam_imu = 0.0
            P_left, P_right = cam_left.P.copy(), cam_right.P.copy()
            left, right = self._stereo_images(key)
            ImageDataOnDisk.undistort_imagery_stereo(left, right, cam_left, cam_right)
            for cam, P in ((cam_left, P_left), (cam_right, P_right)):
                np.testing.assert_array_equal(cam.K, P[:3, :3])
                np.testing.assert_array_equal(cam.R, np.eye(3))
                np.testing.assert_array_equal(cam.D, np.zeros(4))
                np.testing.assert_array_equal(cam.P, P)
            np.testing.assert_array_equal(left.images[1], self.golden[f'{key}_stereo_left_1'])
            np.testing.assert_array_equal(right.images[0], self.golden[f'{key}_stereo_right_0'])

            # Each side uses its own maps: left/right goldens differ beyond the image offset
            self.assertFalse(np.array_equal(self.golden[f'{key}_stereo_left_1'], make_pattern(3)))

    def test_undistort_imagery_stereo_errors(self):
        """Mismatched timeshift, length, or dimensions raise ValueError."""
        cam_left, cam_right = self._stereo_cameras('radial-tangential', RADTAN_D0, RADTAN_D1)
        left, right = self._stereo_images('ts')
        with self.assertRaisesRegex(ValueError, r"timeshift_cam_imu \(0.0\) does not match .*\(0.0125\)"):
            ImageDataOnDisk.undistort_imagery_stereo(left, right, cam_left, cam_right)

        cam_right.timeshift_cam_imu = 0.0
        left, right_three = self._stereo_images('len', right_count=3)
        with self.assertRaisesRegex(ValueError, "image_data_left has 2 entries but image_data_right has 3"):
            ImageDataOnDisk.undistort_imagery_stereo(left, right_three, cam_left, cam_right)

        cam_right.height = 47
        left, right = self._stereo_images('dim')
        with self.assertRaisesRegex(ValueError, r"\(64x47\)"):
            ImageDataOnDisk.undistort_imagery_stereo(left, right, cam_left, cam_right)

        # The left camera was processed before the right one failed
        self.assertEqual(len(left.images.transformations), 1)
        self.assertEqual(len(right.images.transformations), 0)


    def test_crop_to_lidar_fov_clamps_bottom_to_image(self):
        """A LiDAR minimum below the image bottom clamps row_bottom to the image height."""
        data = self._mono_on_disk('clamp', [0], ['1.0'])
        cam = CameraData.from_user_mono('cam', 64, 48, 61.5, 60.25, 31.75, 23.5)
        data.crop_images_to_LiDAR_FOV((-60.0, 5.0), cam)

        # row_top = floor(23.5 - 60.25*tan(5deg)) = 18; row_bottom = min(48, 128) = 48
        self.assertEqual((data.height, cam.height, data.images.shape), (30, 30, (1, 30, 64)))
        np.testing.assert_array_equal(data.images[0], make_pattern(0)[18:48, :])

    def test_crop_to_lidar_fov_zero_height_raises(self):
        """A crop whose clamped rows meet exactly (zero height) raises ValueError."""
        write_png_folder(self.tmp / 'zero', [np.zeros((100, 8), np.uint8)], ['1.0'])
        data = ImageDataOnDisk.from_image_files(self.tmp / 'zero', 'cam')
        cam = CameraData.from_user_mono('cam', 8, 100, 50.0, 50.0, 4.0, 50.0)

        # row_bottom = ceil(50 - 50*1.01) = ceil(-0.5) = 0 and row_top clamps to 0
        with self.assertRaisesRegex(ValueError, "does not intersect"):
            data.crop_images_to_LiDAR_FOV((float(np.degrees(np.arctan(1.01))), 80.0), cam)

    def test_lazy_array_rgb_shape(self):
        """An RGB PNG folder reports a trailing channel axis of 3."""
        rgb = np.arange(2 * 5 * 3, dtype=np.uint8).reshape(2, 5, 3)
        write_png_folder(self.tmp / 'rgb', [rgb, rgb], ['1.0', '2.0'])
        data = ImageDataOnDisk.from_image_files(self.tmp / 'rgb', 'cam')
        self.assertEqual(data.images.shape, (2, 2, 5, 3))
        np.testing.assert_array_equal(data.images[1], rgb)


if __name__ == "__main__":
    unittest.main()
