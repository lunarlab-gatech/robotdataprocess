from contextlib import ExitStack, redirect_stdout
from decimal import Decimal
import io
import numpy as np
import os
from pathlib import Path
from robotdataprocess import CameraData, CoordinateFrame, ImageData, SequentialDataLookupParams, TransformType
from robotdataprocess.data_loading.DataParams import DataParams
from robotdataprocess.data_loading.HerculesDataLoaderSLAM import HerculesDataLoaderSLAM
from robotdataprocess.data_loading.SensorCalibration import CameraType
from test_AirMuseumDataLoaderSLAM import float_times, lookup_params
from typing import Optional
import unittest
from unittest.mock import call, MagicMock, patch


def _translation(x: float, y: float, z: float) -> np.ndarray:
    """4x4 identity rotation with the given translation."""
    T: np.ndarray = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T


class _HerculesFixture(unittest.TestCase):
    """Every robotdataprocess reader HerculesDataLoaderSLAM uses, mocked; load_data passes the mocks on."""

    # Marker matrices returned by the mocked transform chain: A = optical in FLU, B = its inverse, C = LiDAR in FLU
    A: np.ndarray = _translation(1.0, 0.0, 0.0)
    B: np.ndarray = _translation(0.0, 2.0, 0.0)
    C: np.ndarray = _translation(0.0, 0.0, 3.0)

    K_3X3: np.ndarray = np.array([[376, 0, 376], [0, 376, 240], [0, 0, 1]])
    IMG_PARAMS: CameraData = CameraData.from_K_mono('camera', 752, 480, [376, 0, 376, 0, 376, 240, 0, 0, 1],
                                                    [0, 0, 0, 0])
    RGB_TIMES: list = [Decimal('35.1'), Decimal('35.2')]
    DEPTH_TIMES: list = [Decimal('36.1'), Decimal('36.2')]

    # Hardcoded ROMAN-paper extrinsics, copied once from main as a lock
    T_OPT_TO_FLU_HUSKY: np.ndarray = np.array([[-0.0, -1.0, -0.0, 0.055],
                                               [-0.0, -0.0, -1.0, 0.85],
                                               [1.0, 0.0, 0.0, 0.0],
                                               [0.0, 0.0, 0.0, 1.0]])
    T_OPT_TO_FLU_DRONE: np.ndarray = np.array([[-0.0, -1.0, -0.0, 0.055],
                                               [0.17364817766693036, -0.0, -0.9848077530122082, -0.2577384127858673],
                                               [0.9848077530122081, 0.0, 0.17364817766693036, -0.30995307802088673],
                                               [0.0, 0.0, 0.0, 1.0]])
    T_O_TO_OPT_HUSKY: np.ndarray = np.array([[0.0, 0.0, 1.0, 0.0],
                                                    [-1.0, 0.0, 0.0, 0.055],
                                                    [0.0, -1.0, 0.0, 0.85],
                                                    [0.0, 0.0, 0.0, 1.0]])
    T_O_TO_OPT_DRONE: np.ndarray = np.array([[0.0, 0.17364817766693033, 0.984807753012208, 0.35],
                                                    [-1.0, 0.0, 0.0, 0.055],
                                                    [0.0, -0.984807753012208, 0.17364817766693033, -0.2],
                                                    [0.0, 0.0, 0.0, 1.0]])

    CROP_TIMES: dict = {
        "V2.4.C": {"Husky1": ('0.0', '382.85'), "Husky2": ('0.0', '390.90'),
                   "Drone1": ('0.0', '1100.00'), "Drone2": ('0.0', '1190.35')},
        "V2.3.AP": {"Husky1": ('0.0', '772.15'), "Husky2": ('0.0', '741.45'),
                    "Drone1": ('0.0', '1121.80'), "Drone2": ('0.0', '1193.80')},
        "V2.3.AC": {"Husky1": ('0.0', '1125.00'), "Husky2": ('0.0', '1118.80'),
                    "Drone1": ('0.0', '1025.50'), "Drone2": ('0.0', '892.60')},
        "V2.3.C": {"Husky1": ('0.0', '4105.00'), "Husky2": ('0.0', '4105.00'),
                   "Drone1": ('0.0', '4105.00'), "Drone2": ('0.0', '4105.00')},
        "V2.4.F": {"Husky1": ('35.05', '575.55'), "Husky2": ('34.60', '762.35'),
                   "Drone1": ('27.45', '898.10'), "Drone2": ('31.50', '906.85')},
        "SmallTownSequence": {"Husky1": ('0.0', None), "Husky2": ('0.0', None),
                              "Drone1": ('0.0', None), "Drone2": ('0.0', None)},
    }

    def setUp(self) -> None:
        self.stack: ExitStack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(redirect_stdout(io.StringIO()))
        module: str = 'robotdataprocess.data_loading.HerculesDataLoaderSLAM'
        self.img_cls: MagicMock = self.stack.enter_context(patch(f'{module}.ImageDataOnDisk'))
        self.lidar_cls: MagicMock = self.stack.enter_context(patch(f'{module}.LiDARData'))
        self.odom_cls: MagicMock = self.stack.enter_context(patch(f'{module}.OdometryData'))
        self.tf_cls: MagicMock = self.stack.enter_context(patch(f'{module}.TransformationData'))

        # Image readers return a fresh mock per call so each object's own call sequence can be checked
        self.img_cls.from_image_files.side_effect = self._new_rgb
        self.img_cls.from_npy_files.side_effect = self._new_depth
        self.lidar_cls.from_npy_files.side_effect = self._new_lidar

        # Odometry readers return a fresh mock per call with distinct timestamps (10.x, 20.x, ... in creation order)
        self.odom_cls.from_csv.side_effect = self._new_csv
        self.odom_cls.from_tum.side_effect = self._new_tum

        # Transform chain ends in the marker matrices A, B, C
        self.rc: MagicMock = MagicMock(name='H_R_to_C')
        self.bl: MagicMock = MagicMock(name='H_B_to_L')
        self.ro: MagicMock = MagicMock(name='H_R_to_O')
        self.ro_flu: MagicMock = MagicMock(name='H_R_to_O_in_FLU')
        self.rc.apply_transformation_right_side.return_value = self.ro
        self.ro.to_coordinate_frame.return_value = self.ro_flu
        self.ro_flu.as_matrix.return_value = self.A
        self.ro_flu.invert.return_value.as_matrix.return_value = self.B
        self.bl.to_coordinate_frame.return_value.as_matrix.return_value = self.C
        self.tf_cls.from_HERCULES_settings_json.side_effect = self._new_settings_transform
        self._reset()

    def _reset(self) -> None:
        """Clears every recorded call and created mock (used between subTests)."""
        for cls_mock in [self.img_cls, self.lidar_cls, self.odom_cls, self.tf_cls, self.rc, self.bl, self.ro,
                         self.ro_flu]:
            cls_mock.reset_mock()
        self.rgb_mocks: list = []
        self.depth_mocks: list = []
        self.lidar_mocks: list = []
        self.csv_odoms: list = []
        self.tum_odoms: list = []
        self.odom_count: int = 0

    def _new_image(self, times: list) -> MagicMock:
        """Mock image stream with the given timestamps and two placeholder images."""
        img: MagicMock = MagicMock()
        img.timestamps = times
        img.images = ['img0', 'img1']
        return img

    def _new_rgb(self, *args: object) -> MagicMock:
        """Side effect for ImageDataOnDisk.from_image_files."""
        img: MagicMock = self._new_image(self.RGB_TIMES)
        self.rgb_mocks.append(img)
        return img

    def _new_depth(self, *args: object) -> MagicMock:
        """Side effect for ImageDataOnDisk.from_npy_files."""
        img: MagicMock = self._new_image(self.DEPTH_TIMES)
        self.depth_mocks.append(img)
        return img

    def _new_lidar(self, *args: object) -> MagicMock:
        """Side effect for LiDARData.from_npy_files."""
        lidar: MagicMock = MagicMock()
        self.lidar_mocks.append(lidar)
        return lidar

    def _new_odom(self) -> MagicMock:
        """Mock trajectory whose timestamps are (10k + 0.5, 10k + 0.75) for the k-th one created."""
        self.odom_count += 1
        base: int = 10 * self.odom_count
        odom: MagicMock = MagicMock()
        odom.timestamps = [Decimal(f'{base}.5'), Decimal(f'{base}.75')]
        odom.positions = np.zeros((2, 3))
        odom.orientations = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]
        return odom

    def _new_csv(self, *args: object) -> MagicMock:
        """Side effect for OdometryData.from_csv."""
        odom: MagicMock = self._new_odom()
        self.csv_odoms.append(odom)
        return odom

    def _new_tum(self, *args: object) -> MagicMock:
        """Side effect for OdometryData.from_tum."""
        odom: MagicMock = self._new_odom()
        self.tum_odoms.append(odom)
        return odom

    def _new_settings_transform(self, path: str, robot: str, sensor_type: str, name: str) -> MagicMock:
        """Side effect for TransformationData.from_HERCULES_settings_json."""
        if sensor_type == "camera":
            return self.rc
        return self.bl

    def _load(self, robots: list, path: str = "/ds/V2.4.F", use_lidar: bool = False, use_gt_odom: bool = False,
              skip_images: bool = False, skip_odom: bool = False, skip_ground_truth: bool = False,
              replicate: bool = False) -> tuple:
        """Calls load_data with explicit flags."""
        return HerculesDataLoaderSLAM.load_data(path, robots, use_lidar, use_gt_odom, skip_images, skip_odom,
                                                skip_ground_truth, replicate_hercules=replicate)

    def _crop(self, version: str, robot: str) -> tuple:
        """Expected crop (start, end) from the test's literal table."""
        start, end = self.CROP_TIMES[version][robot]
        end_dec: Optional[Decimal] = None if end is None else Decimal(end)
        return Decimal(start), end_dec

    def _gt_csv_call(self, root: str, robot: str) -> object:
        """The expected from_csv call for a robot's ground-truth (or gt-odom) file."""
        return call(Path(f'{root}/data/{robot}/pose_world_frame.txt'), f'{robot}/odom',
                    f'{robot}/ground_truth/base_link', CoordinateFrame.NED, False)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestHerculesLoadData(_HerculesFixture):
    """HerculesDataLoaderSLAM.load_data with every robotdataprocess reader mocked."""

    def test_images_depth_fastlivo_husky_computed_extrinsics(self) -> None:
        robot_data, gt = self._load(["Husky1"])
        s, e = Decimal('35.05'), Decimal('575.55')

        # Image calls
        self.img_cls.from_image_files.assert_called_once_with(Path('/ds/V2.4.F/data/Husky1/rgb_stereo_left'), 'rgb')
        self.assertEqual(self.rgb_mocks[0].mock_calls,
                         [call.crop_data(s, e), call.to_encoding(ImageData.ImageEncoding.BGR8),
                          call.set_lookup_params(SequentialDataLookupParams(time_tol=0.025))])
        self.img_cls.from_npy_files.assert_called_once_with(Path('/ds/V2.4.F/data/Husky1/depth'), 'depth')
        self.assertEqual(self.depth_mocks[0].mock_calls, [call.crop_data(s, e), call.set_lookup_params(SequentialDataLookupParams(time_tol=0.025))])
        self.lidar_cls.from_npy_files.assert_not_called()

        # Image data
        params: DataParams = robot_data["Husky1"]
        self.assertIsNone(params._lidar_data)
        self.assertIs(params._img_data, self.rgb_mocks[0])
        np.testing.assert_array_equal(float_times(params._img_data), np.array([35.1, 35.2]))
        self.assertEqual(lookup_params(params._img_data), SequentialDataLookupParams(time_tol=0.025))
        self.assertEqual(params._img_data.images, ['img0', 'img1'])
        self.assertIs(params._depth_data, self.depth_mocks[0])
        np.testing.assert_array_equal(float_times(params._depth_data), np.array([36.1, 36.2]))
        self.assertEqual(lookup_params(params._depth_data), SequentialDataLookupParams(time_tol=0.025))

        # Both image streams' camera model
        for camera in (CameraType.RGB, CameraType.DEPTH):
            img_data_params: CameraData = params.calibration.get_cam_params(camera)
            np.testing.assert_array_equal(np.array(img_data_params.K).reshape((3, 3)), self.K_3X3)
            np.testing.assert_array_equal(np.array(img_data_params.D), np.array([0, 0, 0, 0]))
            self.assertEqual((img_data_params.width, img_data_params.height), (752, 480))

        # Odometry
        self.odom_cls.from_tum.assert_called_once_with(Path('/ds/V2.4.F/results/FAST-LIVO2/Husky1/V2.4.F.txt'),
                                                       'Husky1/odom', 'Husky1/ground_truth/base_link',
                                                       CoordinateFrame.NED)
        self.assertEqual(self.tum_odoms[0].mock_calls,
                         [call.to_coordinate_frame(CoordinateFrame.FLU), call.crop_data(s, e),
                          call.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=10000.0))])
        pose = params._pose_data
        self.assertIs(pose, self.tum_odoms[0])
        np.testing.assert_array_equal(float_times(pose), np.array([10.5, 10.75]))
        np.testing.assert_array_equal(params.calibration.T_O_to_OPT, self.A)
        self.assertEqual(lookup_params(pose), SequentialDataLookupParams(interp=True, time_tol=10000.0))

        # Extrinsics
        np.testing.assert_array_equal(params.calibration.T_OPT_to_FLU, self.B)
        np.testing.assert_array_equal(params.calibration.T_base_lidar, self.C)

        # Transform calls
        self.assertEqual(self.tf_cls.from_HERCULES_settings_json.mock_calls,
                         [call('/ds/V2.4.F/data/settings.json', 'Husky1', 'camera', 'stereo_left'),
                          call('/ds/V2.4.F/data/settings.json', 'Husky1', 'sensor', 'LidarSensor1')])
        self.tf_cls.optical_wrt_camera.assert_called_once_with(CoordinateFrame.NED, 'stereo_left',
                                                               'stereo_left_optical')
        self.rc.apply_transformation_right_side.assert_called_once_with(self.tf_cls.optical_wrt_camera.return_value)
        self.ro.to_coordinate_frame.assert_called_once_with(CoordinateFrame.FLU, TransformType.ROTATION)
        self.bl.to_coordinate_frame.assert_called_once_with(CoordinateFrame.FLU, TransformType.CHANGE_OF_BASIS)

        # Ground truth
        self.assertEqual(self.odom_cls.from_csv.mock_calls, [self._gt_csv_call('/ds/V2.4.F', 'Husky1')])
        self.assertEqual(self.csv_odoms[0].mock_calls,
                         [call.to_coordinate_frame(CoordinateFrame.FLU), call.crop_data(s, e),
                          call.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=0.05))])
        self.assertEqual(list(gt.keys()), ["Husky1"])
        self.assertIs(gt["Husky1"], self.csv_odoms[0])
        np.testing.assert_array_equal(float_times(gt["Husky1"]), np.array([20.5, 20.75]))

        # DataParams
        self.assertEqual(list(robot_data.keys()), ["Husky1"])
        self.assertEqual(params.dt, 1 / 6)
        self.assertEqual(params.calibration.get_cam_params(CameraType.RGB), self.IMG_PARAMS)
        np.testing.assert_array_equal(params.calibration.T_O_to_OPT, self.A)
        self.assertIsNone(params.time_params)
        self.assertIsNone(params._time_range)

    def test_drone_fastlivo_flu_and_rotation_fix(self) -> None:
        robot_data, _ = self._load(["Drone1"])
        self.odom_cls.from_tum.assert_called_once_with(Path('/ds/V2.4.F/results/FAST-LIVO2/Drone1/V2.4.F.txt'),
                                                       'Drone1/odom', 'Drone1/ground_truth/base_link',
                                                       CoordinateFrame.FLU)
        odom_calls: list = self.tum_odoms[0].mock_calls
        method_names: list = []
        for odom_call in odom_calls:
            method_names.append(odom_call[0])
        self.assertEqual(method_names, ['to_coordinate_frame', '_ori_apply_rotation_right_side', 'crop_data',
                                        'set_lookup_params'])
        self.assertEqual(odom_calls[0], call.to_coordinate_frame(CoordinateFrame.FLU))
        self.assertEqual(odom_calls[2], call.crop_data(Decimal('27.45'), Decimal('898.10')))
        rotation_args: tuple = odom_calls[1][1]
        self.assertEqual(len(rotation_args), 1)
        np.testing.assert_allclose(rotation_args[0].as_matrix(), np.diag([1.0, -1.0, -1.0]), atol=1e-12)
        np.testing.assert_array_equal(robot_data["Drone1"].calibration.T_O_to_OPT, self.A)

    def test_lidar_instead_of_depth(self) -> None:
        robot_data, _ = self._load(["Husky1"], use_lidar=True)
        self.lidar_cls.from_npy_files.assert_called_once_with(Path('/ds/V2.4.F/data/Husky1/lidar'), 'lidar',
                                                              CoordinateFrame.NED)
        self.assertEqual(self.lidar_mocks[0].mock_calls,
                         [call.crop_data(Decimal('35.05'), Decimal('575.55')), call.to_FLU_frame()])
        self.img_cls.from_npy_files.assert_not_called()
        params: DataParams = robot_data["Husky1"]
        self.assertIsNone(params._depth_data)
        self.assertIs(params._lidar_data, self.lidar_mocks[0])
        self.img_cls.from_image_files.assert_called_once_with(Path('/ds/V2.4.F/data/Husky1/rgb_stereo_left'), 'rgb')
        np.testing.assert_array_equal(float_times(params._img_data), np.array([35.1, 35.2]))

    def test_skip_images_ignores_lidar_flag(self) -> None:
        robot_data, gt = self._load(["Husky1"], use_lidar=True, skip_images=True)
        self.assertEqual(self.img_cls.mock_calls, [])
        self.assertEqual(self.lidar_cls.mock_calls, [])
        params: DataParams = robot_data["Husky1"]
        self.assertIsNone(params._img_data)
        self.assertIsNone(params._depth_data)
        self.assertIsNone(params._lidar_data)
        self.assertEqual(self.tf_cls.from_HERCULES_settings_json.call_count, 2)
        np.testing.assert_array_equal(params.calibration.T_OPT_to_FLU, self.B)
        np.testing.assert_array_equal(params.calibration.T_base_lidar, self.C)
        np.testing.assert_array_equal(params.calibration.T_O_to_OPT, self.A)
        self.assertEqual(list(gt.keys()), ["Husky1"])

    def test_gt_odom(self) -> None:
        robot_data, gt = self._load(["Husky1"], use_gt_odom=True)
        self.odom_cls.from_tum.assert_not_called()
        expected_call: object = self._gt_csv_call('/ds/V2.4.F', 'Husky1')
        self.assertEqual(self.odom_cls.from_csv.mock_calls, [expected_call, expected_call])
        self.assertEqual(self.csv_odoms[0].mock_calls,
                         [call.to_coordinate_frame(CoordinateFrame.FLU),
                          call.crop_data(Decimal('35.05'), Decimal('575.55')), call.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=10000.0))])
        pose = robot_data["Husky1"]._pose_data
        np.testing.assert_array_equal(float_times(pose), np.array([10.5, 10.75]))
        np.testing.assert_array_equal(robot_data["Husky1"].calibration.T_O_to_OPT, self.A)
        self.assertEqual(lookup_params(pose).time_tol, 10000)
        np.testing.assert_array_equal(float_times(gt["Husky1"]), np.array([20.5, 20.75]))

    def test_smalltown_liosam(self) -> None:
        expected_offset: np.ndarray = _translation(0.0, 0.0, 0.5)
        for robot in ["Husky1", "Drone2"]:
            with self.subTest(robot=robot):
                self._reset()
                robot_data, gt = self._load([robot], path="/ds/SmallTownSequence")
                self.odom_cls.from_tum.assert_not_called()
                self.assertEqual(self.odom_cls.from_csv.mock_calls[0],
                                 call(Path(f'/ds/SmallTownSequence/results/LIO-SAM/{robot}/odometryHighHertz.csv'),
                                      'world', 'robot', CoordinateFrame.NED, True, None))
                self.assertEqual(self.odom_cls.from_csv.mock_calls[1],
                                 self._gt_csv_call('/ds/SmallTownSequence', robot))
                self.assertEqual(len(self.odom_cls.from_csv.mock_calls), 2)

                # The ndarray argument can't go through call equality, so check names then the matrix
                odom_calls: list = self.csv_odoms[0].mock_calls
                method_names: list = []
                for odom_call in odom_calls:
                    method_names.append(odom_call[0])
                self.assertEqual(method_names, ['apply_transformation_right_side', 'to_coordinate_frame', 'crop_data',
                                                'set_lookup_params'])
                self.assertEqual(len(odom_calls[0][1]), 1)
                np.testing.assert_array_equal(odom_calls[0][1][0], expected_offset)
                self.assertEqual(odom_calls[1], call.to_coordinate_frame(CoordinateFrame.FLU))
                self.assertEqual(odom_calls[2], call.crop_data(Decimal('0.0'), None))
                self.assertEqual(self.csv_odoms[1].mock_calls,
                                 [call.to_coordinate_frame(CoordinateFrame.FLU), call.crop_data(Decimal('0.0'), None),
                                  call.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=0.05))])
                np.testing.assert_array_equal(float_times(robot_data[robot]._pose_data), np.array([10.5, 10.75]))
                np.testing.assert_array_equal(float_times(gt[robot]), np.array([20.5, 20.75]))

    def test_smalltown_gt_odom_skips_liosam(self) -> None:
        self._load(["Husky1"], path="/ds/SmallTownSequence", use_gt_odom=True)
        expected_call: object = self._gt_csv_call('/ds/SmallTownSequence', 'Husky1')
        self.assertEqual(self.odom_cls.from_csv.mock_calls, [expected_call, expected_call])
        self.assertEqual(self.csv_odoms[0].mock_calls,
                         [call.to_coordinate_frame(CoordinateFrame.FLU), call.crop_data(Decimal('0.0'), None),
                          call.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=10000.0))])

    def test_skip_odom(self) -> None:
        robot_data, gt = self._load(["Husky1"], use_gt_odom=True, skip_odom=True)
        self.assertIsNone(robot_data["Husky1"]._pose_data)
        self.odom_cls.from_tum.assert_not_called()
        self.assertEqual(self.odom_cls.from_csv.mock_calls, [self._gt_csv_call('/ds/V2.4.F', 'Husky1')])
        np.testing.assert_array_equal(float_times(gt["Husky1"]), np.array([10.5, 10.75]))
        np.testing.assert_array_equal(robot_data["Husky1"].calibration.T_OPT_to_FLU, self.B)

    def test_skip_ground_truth(self) -> None:
        robot_data, gt = self._load(["Husky1"], skip_ground_truth=True)
        self.assertEqual(gt, {})
        self.assertEqual(list(robot_data.keys()), ["Husky1"])
        self.odom_cls.from_csv.assert_not_called()
        np.testing.assert_array_equal(float_times(robot_data["Husky1"]._pose_data), np.array([10.5, 10.75]))

    def test_replicate_hercules_constants(self) -> None:
        cases: dict = {"Husky1": (self.T_OPT_TO_FLU_HUSKY, self.T_O_TO_OPT_HUSKY),
                       "Drone1": (self.T_OPT_TO_FLU_DRONE, self.T_O_TO_OPT_DRONE)}
        for robot, (T_OPT_to_FLU, T_O_to_OPT) in cases.items():
            with self.subTest(robot=robot):
                self._reset()
                robot_data, gt = self._load([robot], replicate=True)
                params: DataParams = robot_data[robot]
                np.testing.assert_array_equal(params.calibration.T_OPT_to_FLU, T_OPT_to_FLU)
                np.testing.assert_array_equal(params.calibration.T_O_to_OPT, T_O_to_OPT)
                np.testing.assert_array_equal(params.calibration.T_base_lidar, self.C)
                self.assertIs(gt[robot], self.csv_odoms[0])
                self.assertEqual(self.tf_cls.from_HERCULES_settings_json.mock_calls,
                                 [call('/ds/V2.4.F/data/settings.json', robot, 'camera', 'stereo_left'),
                                  call('/ds/V2.4.F/data/settings.json', robot, 'sensor', 'LidarSensor1')])

    def test_multiple_robots_and_order(self) -> None:
        for robots in [["Drone1", "Husky1"], ["Husky1", "Husky2"]]:
            with self.subTest(robots=robots):
                self._reset()
                robot_data, gt = self._load(robots)
                self.assertEqual(list(robot_data.keys()), robots)
                self.assertEqual(list(gt.keys()), robots)
                for index, robot in enumerate(robots):
                    s, e = self._crop("V2.4.F", robot)
                    self.assertEqual(self.rgb_mocks[index].mock_calls[0], call.crop_data(s, e))
                    self.assertEqual(self.depth_mocks[index].mock_calls,
                                     [call.crop_data(s, e), call.set_lookup_params(SequentialDataLookupParams(time_tol=0.025))])
                    self.assertEqual(self.tum_odoms[index].mock_calls[-2:],
                                     [call.crop_data(s, e), call.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=10000.0))])
                    self.assertEqual(self.csv_odoms[index].mock_calls[-2:],
                                     [call.crop_data(s, e), call.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=0.05))])
                    self.assertEqual(self.img_cls.from_image_files.mock_calls[index],
                                     call(Path(f'/ds/V2.4.F/data/{robot}/rgb_stereo_left'), 'rgb'))
                    settings_calls: list = self.tf_cls.from_HERCULES_settings_json.mock_calls[2 * index:2 * index + 2]
                    self.assertEqual(settings_calls,
                                     [call('/ds/V2.4.F/data/settings.json', robot, 'camera', 'stereo_left'),
                                      call('/ds/V2.4.F/data/settings.json', robot, 'sensor', 'LidarSensor1')])

                    # Odometry of robot k was created 2k+1-th and its GT 2k+2-th
                    odom_base: int = 10 * (2 * index + 1)
                    gt_base: int = 10 * (2 * index + 2)
                    np.testing.assert_array_equal(float_times(robot_data[robot]._pose_data),
                                                  np.array([odom_base + 0.5, odom_base + 0.75]))
                    np.testing.assert_array_equal(float_times(gt[robot]), np.array([gt_base + 0.5, gt_base + 0.75]))

    def test_empty_robot_list(self) -> None:
        self.assertEqual(self._load([]), ({}, {}))
        for cls_mock in [self.img_cls, self.lidar_cls, self.odom_cls, self.tf_cls]:
            self.assertEqual(cls_mock.mock_calls, [])

    def test_unknown_robot_raises(self) -> None:
        with self.assertRaises(KeyError):
            self._load(["Husky3"])

    def test_unknown_version_raises(self) -> None:
        with self.assertRaises(KeyError):
            self._load(["Husky1"], path="/ds/V9.9")

    def test_unknown_version_empty_robots_raises(self) -> None:
        with self.assertRaises(KeyError):
            self._load([], path="/ds/V9.9")

    def test_class_constants_lock(self) -> None:
        expected_crop: dict = {}
        for version, robots in self.CROP_TIMES.items():
            expected_crop[version] = {}
            for robot in robots:
                expected_crop[version][robot] = self._crop(version, robot)
        self.assertEqual(HerculesDataLoaderSLAM.CROP_TIMES, expected_crop)
        self.assertEqual(HerculesDataLoaderSLAM.K, [376, 0, 376, 0, 376, 240, 0, 0, 1])
        self.assertEqual(HerculesDataLoaderSLAM.D, [0, 0, 0, 0])
        self.assertEqual(HerculesDataLoaderSLAM.WIDTH, 752)
        self.assertEqual(HerculesDataLoaderSLAM.HEIGHT, 480)

        expected_matrices: dict = {
            "T_OPT_TO_FLU": {"Husky1": self.T_OPT_TO_FLU_HUSKY, "Husky2": self.T_OPT_TO_FLU_HUSKY,
                             "Drone1": self.T_OPT_TO_FLU_DRONE, "Drone2": self.T_OPT_TO_FLU_DRONE},
            "T_O_TO_OPT": {"Husky1": self.T_O_TO_OPT_HUSKY, "Husky2": self.T_O_TO_OPT_HUSKY,
                                  "Drone1": self.T_O_TO_OPT_DRONE, "Drone2": self.T_O_TO_OPT_DRONE},
        }
        for table_name, expected_table in expected_matrices.items():
            actual_table: dict = getattr(HerculesDataLoaderSLAM, table_name)
            self.assertEqual(list(actual_table.keys()), list(expected_table.keys()))
            for robot, expected in expected_table.items():
                with self.subTest(table=table_name, robot=robot):
                    np.testing.assert_array_equal(actual_table[robot], expected)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestHerculesHelpers(_HerculesFixture):
    """get_calibration, get_gt_pose and load_sensor_streams on their own: each reads only what it returns."""

    def _assert_img_params(self, img_data_params: CameraData) -> None:
        """img_data_params is the dataset's camera model."""
        np.testing.assert_array_equal(img_data_params.K, self.K_3X3)
        np.testing.assert_array_equal(img_data_params.D, np.array([0, 0, 0, 0]))
        self.assertEqual((img_data_params.width, img_data_params.height), (752, 480))

    def test_get_calibration_derived(self) -> None:
        calibration = HerculesDataLoaderSLAM.get_calibration("/ds/V2.4.F", "Husky1")
        self.assertEqual(self.tf_cls.from_HERCULES_settings_json.mock_calls,
                         [call('/ds/V2.4.F/data/settings.json', 'Husky1', 'camera', 'stereo_left'),
                          call('/ds/V2.4.F/data/settings.json', 'Husky1', 'sensor', 'LidarSensor1')])
        self.tf_cls.optical_wrt_camera.assert_called_once_with(CoordinateFrame.NED, 'stereo_left',
                                                               'stereo_left_optical')
        self.rc.apply_transformation_right_side.assert_called_once_with(self.tf_cls.optical_wrt_camera.return_value)
        self.ro.to_coordinate_frame.assert_called_once_with(CoordinateFrame.FLU, TransformType.ROTATION)
        self.bl.to_coordinate_frame.assert_called_once_with(CoordinateFrame.FLU, TransformType.CHANGE_OF_BASIS)
        np.testing.assert_array_equal(calibration.T_OPT_to_FLU, self.B)
        np.testing.assert_array_equal(calibration.T_O_to_OPT, self.A)
        np.testing.assert_array_equal(calibration.T_base_lidar, self.C)
        self._assert_img_params(calibration.get_cam_params(CameraType.RGB))
        self.assertIs(calibration.get_cam_params(CameraType.DEPTH), calibration.get_cam_params(CameraType.RGB))

        # Calibration reads no sensor streams
        for cls_mock in [self.img_cls, self.lidar_cls, self.odom_cls]:
            self.assertEqual(cls_mock.mock_calls, [])

    def test_get_calibration_replicate_constants(self) -> None:
        cases: dict = {"Husky2": (self.T_OPT_TO_FLU_HUSKY, self.T_O_TO_OPT_HUSKY),
                       "Drone2": (self.T_OPT_TO_FLU_DRONE, self.T_O_TO_OPT_DRONE)}
        for robot, (T_OPT_to_FLU, T_O_to_OPT) in cases.items():
            with self.subTest(robot=robot):
                self._reset()
                calibration = HerculesDataLoaderSLAM.get_calibration("/ds/V2.4.F", robot, replicate_hercules=True)
                np.testing.assert_array_equal(calibration.T_OPT_to_FLU, T_OPT_to_FLU)
                np.testing.assert_array_equal(calibration.T_O_to_OPT, T_O_to_OPT)
                np.testing.assert_array_equal(calibration.T_base_lidar, self.C)
                self._assert_img_params(calibration.get_cam_params(CameraType.RGB))

    def test_get_calibration_replicate_unknown_robot_raises(self) -> None:
        with self.assertRaises(KeyError):
            HerculesDataLoaderSLAM.get_calibration("/ds/V2.4.F", "Husky3", replicate_hercules=True)

    def test_get_gt_pose_every_version(self) -> None:
        for version in self.CROP_TIMES:
            for robot in ["Husky1", "Drone2"]:
                with self.subTest(version=version, robot=robot):
                    self._reset()
                    gt = HerculesDataLoaderSLAM.get_gt_pose(f"/ds/{version}", robot)
                    self.assertEqual(self.odom_cls.from_csv.mock_calls, [self._gt_csv_call(f'/ds/{version}', robot)])
                    s, e = self._crop(version, robot)
                    self.assertEqual(self.csv_odoms[0].mock_calls,
                                     [call.to_coordinate_frame(CoordinateFrame.FLU), call.crop_data(s, e),
                                      call.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=0.05))])
                    self.assertIs(gt, self.csv_odoms[0])
                    np.testing.assert_array_equal(float_times(gt), np.array([10.5, 10.75]))
                    for cls_mock in [self.img_cls, self.lidar_cls, self.tf_cls]:
                        self.assertEqual(cls_mock.mock_calls, [])
                    self.odom_cls.from_tum.assert_not_called()

    def test_get_gt_pose_unknown_version_raises(self) -> None:
        with self.assertRaises(KeyError):
            HerculesDataLoaderSLAM.get_gt_pose("/ds/V9.9", "Husky1")

    def test_load_sensor_streams_depth_rgb_unconverted(self) -> None:
        rgb, depth, lidar, odom = HerculesDataLoaderSLAM.load_sensor_streams("/ds/V2.4.F", "Husky1", False, False)
        s, e = Decimal('35.05'), Decimal('575.55')
        self.assertIs(rgb, self.rgb_mocks[0])
        self.assertIs(depth, self.depth_mocks[0])
        self.assertIsNone(lidar)
        self.assertIs(odom, self.tum_odoms[0])

        # RGB stays in its on-disk encoding: cropped, never converted
        self.assertEqual(self.rgb_mocks[0].mock_calls, [call.crop_data(s, e)])
        self.assertEqual(self.depth_mocks[0].mock_calls, [call.crop_data(s, e)])
        self.assertEqual(self.tum_odoms[0].mock_calls, [call.to_coordinate_frame(CoordinateFrame.FLU),
                                                        call.crop_data(s, e)])
        self.assertEqual(self.tf_cls.mock_calls, [])
        self.odom_cls.from_csv.assert_not_called()

    def test_load_sensor_streams_lidar_and_skips(self) -> None:
        cases: dict = {
            'lidar': (dict(use_lidar=True), ('rgb', None, 'lidar', 'odom')),
            'skip_images': (dict(use_lidar=True, skip_images=True), (None, None, None, 'odom')),
            'skip_odom': (dict(skip_odom=True), ('rgb', 'depth', None, None)),
            'gt_odom': (dict(use_gt_odom=True), ('rgb', 'depth', None, 'gt')),
        }
        for name, (kwargs, expected) in cases.items():
            with self.subTest(case=name):
                self._reset()
                flags: dict = dict(use_lidar=False, use_gt_odom=False)
                flags.update(kwargs)
                streams: tuple = HerculesDataLoaderSLAM.load_sensor_streams(
                    "/ds/V2.4.F", "Husky1", flags.pop('use_lidar'), flags.pop('use_gt_odom'), **flags)
                lookup: dict = {'rgb': self.rgb_mocks, 'depth': self.depth_mocks, 'lidar': self.lidar_mocks,
                                'odom': self.tum_odoms, 'gt': self.csv_odoms}
                for actual, kind in zip(streams, expected):
                    if kind is None:
                        self.assertIsNone(actual)
                    else:
                        self.assertIs(actual, lookup[kind][0])


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestLoaderIntrinsicsSkew(unittest.TestCase):
    """ Hercules' fixed intrinsics have zero skew and a [0, 0, 1] last row (other loaders read K from data). """

    def test_hercules(self) -> None:
        K: np.ndarray = np.array(HerculesDataLoaderSLAM.K).reshape((3, 3))
        self.assertEqual(K[0, 1], 0)
        self.assertEqual(K[2].tolist(), [0, 0, 1])



@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestHerculesGetPath(unittest.TestCase):
    """get_path: a version's folder under the folder that holds the dataset folders."""

    def test_get_path(self) -> None:
        for version in ("V2.4.F", "SmallTownSequence"):
            with self.subTest(version=version):
                self.assertEqual(HerculesDataLoaderSLAM.get_path(version, "/d"),
                                 Path(f'/d/Hercules_datasets/{version}'))


if __name__ == '__main__':
    unittest.main()
