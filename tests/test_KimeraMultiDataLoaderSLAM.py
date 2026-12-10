from contextlib import ExitStack, redirect_stdout
from decimal import Decimal
import io
import numpy as np
import os
from pathlib import Path
from robotdataprocess import CameraData, CoordinateFrame, ImageData, SequentialDataLookupParams
from robotdataprocess.data_loading.DataParams import DataParams
from robotdataprocess.data_loading.KimeraMultiDataLoaderSLAM import KimeraMultiDataLoaderSLAM
from robotdataprocess.data_loading.SensorCalibration import CameraType
from test_AirMuseumDataLoaderSLAM import float_times, lookup_params
import unittest
from unittest.mock import call, MagicMock, patch


class _KimeraMultiFixture(unittest.TestCase):
    """Every robotdataprocess reader KimeraMultiDataLoaderSLAM uses, mocked; the converters stay real."""

    SEQUENCE: str = "campus_tunnels_1207_compressed"

    # Distinct RGB and depth camera models, so a swap between them is visible
    RGB_K: np.ndarray = np.array([[380.0, 0.0, 320.0], [0.0, 381.0, 240.0], [0.0, 0.0, 1.0]])
    DEPTH_K: np.ndarray = np.array([[390.0, 0.0, 321.0], [0.0, 391.0, 241.0], [0.0, 0.0, 1.0]])
    RGB_D: np.ndarray = np.array([0.1, 0.2, 0.0, 0.0, 0.0])
    DEPTH_D: np.ndarray = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    WIDTH: int = 640
    HEIGHT: int = 480

    RGB_TIMES: list = [Decimal('1.1'), Decimal('1.2')]
    DEPTH_TIMES: list = [Decimal('2.1'), Decimal('2.2')]

    # Literal lock of the hardcoded camera->FLU extrinsic
    T_OPT_TO_GTF: np.ndarray = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float64)

    def setUp(self) -> None:
        self.stack: ExitStack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(redirect_stdout(io.StringIO()))
        module: str = 'robotdataprocess.data_loading.KimeraMultiDataLoaderSLAM'
        self.cam_cls: MagicMock = self.stack.enter_context(patch(f'{module}.CameraData'))
        self.img_cls: MagicMock = self.stack.enter_context(patch(f'{module}.ImageDataOnDisk'))
        self.odom_cls: MagicMock = self.stack.enter_context(patch(f'{module}.OdometryData'))

        self.cam_cls.from_ros1_bag.side_effect = self._new_camera_info
        self.cam_cls.from_K_mono.side_effect = CameraData.from_K_mono
        self.img_cls.from_ros1_bag.side_effect = self._new_bag_images
        self.odom_cls.from_csv.side_effect = self._new_csv
        self.odom_cls.from_ros1_bag.side_effect = self._new_bag_odom
        self.rgb_encoding: object = ImageData.ImageEncoding.BGR8
        self.depth_encoding: object = ImageData.ImageEncoding._16UC1
        self.depth_width: int = self.WIDTH
        self.depth_height: int = self.HEIGHT
        self._reset()

    def _reset(self) -> None:
        """Clears every recorded call and created mock (used between subTests)."""
        for cls_mock in [self.cam_cls, self.img_cls, self.odom_cls]:
            cls_mock.reset_mock()
        self.csv_odoms: list = []
        self.bag_odoms: list = []
        self.odom_count: int = 0

    def _new_camera_info(self, bag: Path, topic: str) -> MagicMock:
        """Side effect for CameraData.from_ros1_bag: the RGB or depth model, by topic."""
        info: MagicMock = MagicMock()
        if topic.endswith('/color/camera_info'):
            info.K, info.D, info.width, info.height = self.RGB_K, self.RGB_D, self.WIDTH, self.HEIGHT
        else:
            info.K, info.D, info.width, info.height = self.DEPTH_K, self.DEPTH_D, self.depth_width, self.depth_height
        return info

    def _new_bag_images(self, bag: Path, topic: str) -> MagicMock:
        """Side effect for ImageDataOnDisk.from_ros1_bag: the RGB or depth stream, by topic."""
        img: MagicMock = MagicMock()
        img.images = ['img0', 'img1']
        if topic.endswith('/color/image_raw/compressed'):
            img.timestamps, img.encoding = self.RGB_TIMES, self.rgb_encoding
        else:
            img.timestamps, img.encoding = self.DEPTH_TIMES, self.depth_encoding
        return img

    def _new_odom(self) -> MagicMock:
        """Mock trajectory whose timestamps are (10k + 0.5, 10k + 0.75) and positions k for the k-th one created."""
        self.odom_count += 1
        base: int = 10 * self.odom_count
        odom: MagicMock = MagicMock()
        odom.timestamps = [Decimal(f'{base}.5'), Decimal(f'{base}.75')]
        odom.positions = np.full((2, 3), float(self.odom_count))
        odom.orientations = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]
        return odom

    def _new_csv(self, *args: object, **kwargs: object) -> MagicMock:
        """Side effect for OdometryData.from_csv (ground truth)."""
        odom: MagicMock = self._new_odom()
        self.csv_odoms.append(odom)
        return odom

    def _new_bag_odom(self, *args: object) -> MagicMock:
        """Side effect for OdometryData.from_ros1_bag (Kimera-VIO odometry)."""
        odom: MagicMock = self._new_odom()
        self.bag_odoms.append(odom)
        return odom

    def _load(self, robots: list, sequence: str = SEQUENCE, use_lidar: bool = False, use_gt_odom: bool = False,
              skip_images: bool = False, skip_odom: bool = False, skip_ground_truth: bool = False) -> tuple:
        """Calls load_data with explicit flags."""
        return KimeraMultiDataLoaderSLAM.load_data("/km", robots, use_lidar, use_gt_odom, skip_images, skip_odom,
                                                   skip_ground_truth, sequence=sequence)

    def _gt_csv_call(self, seq_num: str, robot: str) -> object:
        """The expected from_csv call for a robot's ground-truth file."""
        return call(Path(f'/km/ground_truth/{seq_num}/{robot}_gt_odom.csv'), 'world', 'robot', CoordinateFrame.FLU,
                    True, None, ts_in_ns=True)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestKimeraMultiLoadData(_KimeraMultiFixture):
    """KimeraMultiDataLoaderSLAM.load_data with every robotdataprocess reader mocked."""

    def test_images_odometry_and_ground_truth(self) -> None:
        robot_data, gt = self._load(["acl_jackal"])
        bag: Path = Path(f'/km/{self.SEQUENCE}/12_07_acl_jackal.bag')

        # Image and camera-info topics, all from the robot's sequence bag
        self.assertEqual(self.img_cls.from_ros1_bag.mock_calls,
                         [call(bag, '/acl_jackal/forward/color/image_raw/compressed'),
                          call(bag, '/acl_jackal/forward/depth/image_rect_raw')])
        self.assertEqual(self.cam_cls.from_ros1_bag.mock_calls,
                         [call(bag, '/acl_jackal/forward/color/camera_info'),
                          call(bag, '/acl_jackal/forward/depth/camera_info')])

        # Image data, each stream with its own camera model
        params: DataParams = robot_data["acl_jackal"]
        for img_data, times, camera, K, D in ((params._img_data, [1.1, 1.2], CameraType.RGB, self.RGB_K, self.RGB_D),
                                              (params._depth_data, [2.1, 2.2], CameraType.DEPTH, self.DEPTH_K,
                                               self.DEPTH_D)):
            np.testing.assert_array_equal(float_times(img_data), np.array(times))
            self.assertEqual(lookup_params(img_data), SequentialDataLookupParams(time_tol=0.083333333))
            self.assertEqual(img_data.images, ['img0', 'img1'])
            np.testing.assert_array_equal(np.array(params.calibration.get_cam_params(camera).K).reshape((3, 3)), K)
            np.testing.assert_array_equal(params.calibration.get_cam_params(camera).D, D)
            self.assertEqual(params.calibration.get_cam_params(camera).width, self.WIDTH)
            self.assertEqual(params.calibration.get_cam_params(camera).height, self.HEIGHT)

        # img_data_params is the RGB model
        np.testing.assert_array_equal(params.calibration.get_cam_params(CameraType.RGB).K, self.RGB_K)
        np.testing.assert_array_equal(params.calibration.get_cam_params(CameraType.RGB).D, self.RGB_D)
        self.assertEqual((params.calibration.get_cam_params(CameraType.RGB).width, params.calibration.get_cam_params(CameraType.RGB).height), (self.WIDTH, self.HEIGHT))

        # Kimera-VIO odometry, not post-multiplied
        self.odom_cls.from_ros1_bag.assert_called_once_with(
            Path(f'/km/{self.SEQUENCE}/Kimera-VIO-Odom/acl_jackal.bag'), '/acl_jackal/kimera_vio_ros/odometry',
            CoordinateFrame.NONE)
        pose = params._pose_data
        self.assertIs(pose, self.bag_odoms[0])
        np.testing.assert_array_equal(float_times(pose), np.array([10.5, 10.75]))
        self.assertEqual(lookup_params(pose), SequentialDataLookupParams(interp=True, time_tol=10.0))
        self.assertIsNone(params.calibration.T_O_to_OPT)

        # Ground truth
        self.assertEqual(self.odom_cls.from_csv.mock_calls, [self._gt_csv_call('1207', 'acl_jackal')])
        self.assertEqual(list(gt.keys()), ["acl_jackal"])
        self.assertIs(gt["acl_jackal"], self.csv_odoms[0])
        np.testing.assert_array_equal(float_times(gt["acl_jackal"]), np.array([20.5, 20.75]))
        self.assertEqual(lookup_params(gt["acl_jackal"]), SequentialDataLookupParams(interp=True, time_tol=10.0))

        # DataParams
        self.assertEqual(list(robot_data.keys()), ["acl_jackal"])
        np.testing.assert_array_equal(params.calibration.T_OPT_to_GTF, self.T_OPT_TO_GTF)
        self.assertEqual(params.calibration.T_OPT_to_GTF.dtype, np.float64)
        self.assertEqual(params.dt, 1 / 6)
        self.assertIsNone(params._lidar_data)
        self.assertIsNone(params.calibration.T_base_lidar)

    def test_sequence_number_parsing(self) -> None:
        self._load(["thoth"], sequence="campus_outdoor_1014")
        bag: Path = Path('/km/campus_outdoor_1014/10_14_thoth.bag')
        self.assertEqual(self.img_cls.from_ros1_bag.mock_calls[0], call(bag, '/thoth/forward/color/image_raw/compressed'))
        self.assertEqual(self.odom_cls.from_csv.mock_calls, [self._gt_csv_call('1014', 'thoth')])

    def test_sequence_without_number_raises(self) -> None:
        with self.assertRaises(AttributeError):
            self._load(["thoth"], sequence="campus_outdoor")

    def test_lidar_raises_before_reading(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "LiDAR"):
            self._load(["acl_jackal"], use_lidar=True)
        for reader in (self.img_cls.from_ros1_bag, self.cam_cls.from_ros1_bag, self.odom_cls.from_csv,
                       self.odom_cls.from_ros1_bag):
            reader.assert_not_called()

    def test_image_asserts(self) -> None:
        cases: dict = {
            'rgb not BGR8': dict(rgb_encoding=ImageData.ImageEncoding.RGB8),
            'depth not 16UC1': dict(depth_encoding=ImageData.ImageEncoding._32FC1),
            'width mismatch': dict(depth_width=self.WIDTH + 1),
            'height mismatch': dict(depth_height=self.HEIGHT + 1),
        }
        for name, overrides in cases.items():
            with self.subTest(case=name):
                self._reset()
                self.rgb_encoding, self.depth_encoding = ImageData.ImageEncoding.BGR8, ImageData.ImageEncoding._16UC1
                self.depth_width, self.depth_height = self.WIDTH, self.HEIGHT
                for attr, value in overrides.items():
                    setattr(self, attr, value)
                with self.assertRaises(AssertionError):
                    self._load(["acl_jackal"])

    def test_skip_images(self) -> None:
        robot_data, _ = self._load(["acl_jackal"], skip_images=True)
        self.img_cls.from_ros1_bag.assert_not_called()
        params: DataParams = robot_data["acl_jackal"]
        self.assertIsNone(params._img_data)
        self.assertIsNone(params._depth_data)
        self.assertIsNotNone(params._pose_data)

        # The camera model is calibration, so it is read even without images
        bag: Path = Path(f'/km/{self.SEQUENCE}/12_07_acl_jackal.bag')
        self.assertEqual(self.cam_cls.from_ros1_bag.mock_calls,
                         [call(bag, '/acl_jackal/forward/color/camera_info'),
                          call(bag, '/acl_jackal/forward/depth/camera_info')])
        np.testing.assert_array_equal(params.calibration.get_cam_params(CameraType.RGB).K, self.RGB_K)

    def test_skip_odom(self) -> None:
        robot_data, gt = self._load(["acl_jackal"], skip_odom=True)
        self.odom_cls.from_ros1_bag.assert_not_called()
        self.assertIsNone(robot_data["acl_jackal"]._pose_data)
        self.assertEqual(self.odom_cls.from_csv.mock_calls, [self._gt_csv_call('1207', 'acl_jackal')])
        self.assertIn("acl_jackal", gt)

    def test_gt_odom_raises_after_reading(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "local coordinate frame"):
            self._load(["acl_jackal"], use_gt_odom=True)
        self.assertEqual(self.odom_cls.from_csv.mock_calls, [self._gt_csv_call('1207', 'acl_jackal')])
        self.odom_cls.from_ros1_bag.assert_not_called()

    def test_skip_odom_wins_over_gt_odom(self) -> None:
        robot_data, _ = self._load(["acl_jackal"], use_gt_odom=True, skip_odom=True)
        self.assertIsNone(robot_data["acl_jackal"]._pose_data)

    def test_skip_ground_truth(self) -> None:
        robot_data, gt = self._load(["acl_jackal"], skip_ground_truth=True)
        self.odom_cls.from_csv.assert_not_called()
        self.assertEqual(gt, {})
        self.assertIsNotNone(robot_data["acl_jackal"]._pose_data)

    def test_multiple_robots_order_and_empty(self) -> None:
        robot_data, gt = self._load(["thoth", "acl_jackal", "sobek"])
        self.assertEqual(list(robot_data.keys()), ["thoth", "acl_jackal", "sobek"])
        self.assertEqual(list(gt.keys()), ["thoth", "acl_jackal", "sobek"])
        self.assertEqual(self.odom_cls.from_csv.mock_calls,
                         [self._gt_csv_call('1207', r) for r in ["thoth", "acl_jackal", "sobek"]])
        np.testing.assert_array_equal(float_times(robot_data["acl_jackal"]._pose_data), np.array([30.5, 30.75]))

        self._reset()
        self.assertEqual(self._load([]), ({}, {}))
        self.img_cls.from_ros1_bag.assert_not_called()


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestKimeraMultiHelpers(_KimeraMultiFixture):
    """get_calibration, get_gt_pose and load_sensor_streams on their own: each reads only what it returns."""

    def test_get_calibration_reads_only_camera_info(self) -> None:
        calibration = KimeraMultiDataLoaderSLAM.get_calibration("/km", "acl_jackal", sequence=self.SEQUENCE)
        bag: Path = Path(f'/km/{self.SEQUENCE}/12_07_acl_jackal.bag')
        self.assertEqual(self.cam_cls.from_ros1_bag.mock_calls,
                         [call(bag, '/acl_jackal/forward/color/camera_info'),
                          call(bag, '/acl_jackal/forward/depth/camera_info')])

        # RGB model, the separate depth model, the fixed extrinsic, and no post-multiply or LiDAR
        for img_data_params, K, D in ((calibration.get_cam_params(CameraType.RGB), self.RGB_K, self.RGB_D),
                                      (calibration.get_cam_params(CameraType.DEPTH), self.DEPTH_K, self.DEPTH_D)):
            np.testing.assert_array_equal(img_data_params.K, K)
            np.testing.assert_array_equal(img_data_params.D, D)
            self.assertEqual((img_data_params.width, img_data_params.height), (self.WIDTH, self.HEIGHT))
        np.testing.assert_array_equal(calibration.T_OPT_to_GTF, self.T_OPT_TO_GTF)
        self.assertIsNone(calibration.T_O_to_OPT)
        self.assertIsNone(calibration.T_base_lidar)
        for reader in (self.img_cls.from_ros1_bag, self.odom_cls.from_csv, self.odom_cls.from_ros1_bag):
            reader.assert_not_called()

    def test_get_calibration_size_mismatch_raises(self) -> None:
        for attr in ('depth_width', 'depth_height'):
            with self.subTest(mismatch=attr):
                self._reset()
                self.depth_width, self.depth_height = self.WIDTH, self.HEIGHT
                setattr(self, attr, getattr(self, attr) + 1)
                with self.assertRaises(AssertionError):
                    KimeraMultiDataLoaderSLAM.get_calibration("/km", "acl_jackal", sequence=self.SEQUENCE)

    def test_get_calibration_sequence_without_number_raises(self) -> None:
        with self.assertRaisesRegex(AttributeError, "'NoneType' object has no attribute 'group'"):
            KimeraMultiDataLoaderSLAM.get_calibration("/km", "acl_jackal", sequence="campus_outdoor")

    def test_get_gt_pose(self) -> None:
        gt = KimeraMultiDataLoaderSLAM.get_gt_pose("/km", "thoth", sequence="campus_outdoor_1014")
        self.assertEqual(self.odom_cls.from_csv.mock_calls, [self._gt_csv_call('1014', 'thoth')])
        self.assertIs(gt, self.csv_odoms[0])
        np.testing.assert_array_equal(float_times(gt), np.array([10.5, 10.75]))
        self.assertEqual(lookup_params(gt), SequentialDataLookupParams(interp=True, time_tol=10.0))
        for reader in (self.img_cls.from_ros1_bag, self.cam_cls.from_ros1_bag, self.odom_cls.from_ros1_bag):
            reader.assert_not_called()

    def test_load_sensor_streams(self) -> None:
        rgb, depth, lidar, odom = KimeraMultiDataLoaderSLAM.load_sensor_streams(
            "/km", "acl_jackal", False, False, sequence=self.SEQUENCE)
        bag: Path = Path(f'/km/{self.SEQUENCE}/12_07_acl_jackal.bag')
        self.assertEqual(self.img_cls.from_ros1_bag.mock_calls,
                         [call(bag, '/acl_jackal/forward/color/image_raw/compressed'),
                          call(bag, '/acl_jackal/forward/depth/image_rect_raw')])
        self.assertEqual(rgb.timestamps, self.RGB_TIMES)
        self.assertEqual(depth.timestamps, self.DEPTH_TIMES)
        self.assertIsNone(lidar)
        self.assertIs(odom, self.bag_odoms[0])
        self.odom_cls.from_ros1_bag.assert_called_once_with(
            Path(f'/km/{self.SEQUENCE}/Kimera-VIO-Odom/acl_jackal.bag'), '/acl_jackal/kimera_vio_ros/odometry',
            CoordinateFrame.NONE)
        self.cam_cls.from_ros1_bag.assert_not_called()

    def test_load_sensor_streams_encoding_asserts(self) -> None:
        for attr, value in (('rgb_encoding', ImageData.ImageEncoding.RGB8),
                            ('depth_encoding', ImageData.ImageEncoding._32FC1)):
            with self.subTest(case=attr):
                self._reset()
                self.rgb_encoding, self.depth_encoding = ImageData.ImageEncoding.BGR8, ImageData.ImageEncoding._16UC1
                setattr(self, attr, value)
                with self.assertRaises(AssertionError):
                    KimeraMultiDataLoaderSLAM.load_sensor_streams("/km", "acl_jackal", False, False,
                                                                  sequence=self.SEQUENCE)

    def test_load_sensor_streams_flags(self) -> None:
        rgb, depth, _, odom = KimeraMultiDataLoaderSLAM.load_sensor_streams(
            "/km", "acl_jackal", False, False, skip_images=True, sequence=self.SEQUENCE)
        self.assertEqual((rgb, depth), (None, None))
        self.assertIs(odom, self.bag_odoms[0])

        self._reset()
        _, _, _, odom = KimeraMultiDataLoaderSLAM.load_sensor_streams(
            "/km", "acl_jackal", False, False, skip_odom=True, sequence=self.SEQUENCE)
        self.assertIsNone(odom)
        self.odom_cls.from_ros1_bag.assert_not_called()

        self._reset()
        with self.assertRaisesRegex(NotImplementedError, "local coordinate frame"):
            KimeraMultiDataLoaderSLAM.load_sensor_streams("/km", "acl_jackal", False, True, sequence=self.SEQUENCE)
        self.assertEqual(self.odom_cls.from_csv.mock_calls, [self._gt_csv_call('1207', 'acl_jackal')])

        self._reset()
        with self.assertRaisesRegex(NotImplementedError, "LiDAR"):
            KimeraMultiDataLoaderSLAM.load_sensor_streams("/km", "acl_jackal", True, False, sequence=self.SEQUENCE)
        self.img_cls.from_ros1_bag.assert_not_called()


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestKimeraMultiGetPath(unittest.TestCase):
    """KimeraMultiDataLoaderSLAM.get_path ignores the version: every sequence lives under one data dir."""

    def test_path(self) -> None:
        for version in ("campus_tunnels_1207_compressed", "anything"):
            with self.subTest(version=version):
                self.assertEqual(KimeraMultiDataLoaderSLAM.get_path(version, "/home/u"),
                                 Path('/home/u/data/Kimera-Multi_Dataset/data'))


if __name__ == "__main__":
    unittest.main()
