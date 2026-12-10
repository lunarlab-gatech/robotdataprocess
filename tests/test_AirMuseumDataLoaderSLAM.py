from contextlib import ExitStack, redirect_stdout
from decimal import Decimal
import io
import numpy as np
import os
from pathlib import Path
from robotdataprocess import CameraData, CoordinateFrame, ImageData, SequentialDataLookupParams, TransformType
from robotdataprocess.data_loading.AirMuseumDataLoaderSLAM import AirMuseumDataLoaderSLAM
from robotdataprocess.data_loading.DataParams import DataParams
from robotdataprocess.data_loading.SensorCalibration import CameraType
from robotdataprocess.utils.conversion_utils import dec_arr_to_float_arr
from scipy.spatial.transform import Rotation as R
import unittest
from unittest.mock import call, MagicMock, patch


def _translation(x: float, y: float, z: float) -> np.ndarray:
    """4x4 identity rotation with the given translation."""
    T: np.ndarray = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T


def float_times(stream: MagicMock) -> np.ndarray:
    """A mocked stream's timestamps as the float64 seconds its lookups compute on (shared by the loader tests)."""
    return dec_arr_to_float_arr(np.array(stream.timestamps))


def lookup_params(stream: MagicMock) -> SequentialDataLookupParams:
    """The lookup params a loader set on a mocked stream, asserting it set them exactly once (shared too)."""
    stream.set_lookup_params.assert_called_once()
    return stream.set_lookup_params.call_args.args[0]


class _AirMuseumFixture(unittest.TestCase):
    """Every robotdataprocess reader AirMuseumDataLoaderSLAM uses, mocked; load_data passes the mocks on."""

    # Marker matrices from the mocked transform chain: A = H_O_to_I after the axes fix, B = its inverse, C = H_I_to_OR^-1
    A: np.ndarray = _translation(1.0, 0.0, 0.0)
    B: np.ndarray = _translation(0.0, 2.0, 0.0)
    C: np.ndarray = _translation(0.0, 0.0, 3.0)

    # Rectified left-camera model, and a non-identity rectification rotation
    # Raw Kalibr model, and the rectified one (P[:3, :3], no distortion) that undistortion leaves the left camera with
    K_RAW: np.ndarray = np.array([[450.0, 0.0, 330.0], [0.0, 455.0, 250.0], [0.0, 0.0, 1.0]])
    D: list = [0.1, 0.2, 0.0, 0.0]
    K_3X3: np.ndarray = np.array([[400.0, 0.0, 320.0], [0.0, 410.0, 240.0], [0.0, 0.0, 1.0]])
    D_RECTIFIED: np.ndarray = np.zeros(4)
    WIDTH: int = 640
    HEIGHT: int = 480
    R_RECTIFY: np.ndarray = R.from_euler('z', 30, degrees=True).as_matrix()

    LEFT_TIMES: list = [Decimal('1.1'), Decimal('1.2')]
    DEPTH_TIMES: list = [Decimal('2.1'), Decimal('2.2')]

    # Literal locks of the class tables
    ROBOTS: list = ["drone", "robotA", "robotB", "robotC"]
    FRAMES: dict = {"drone": CoordinateFrame.FLU, "robotA": CoordinateFrame.UFL,
                    "robotB": CoordinateFrame.UFL, "robotC": CoordinateFrame.FUR}

    def setUp(self) -> None:
        self.stack: ExitStack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(redirect_stdout(io.StringIO()))
        module: str = 'robotdataprocess.data_loading.AirMuseumDataLoaderSLAM'
        self.cam_cls: MagicMock = self.stack.enter_context(patch(f'{module}.CameraData'))
        self.img_cls: MagicMock = self.stack.enter_context(patch(f'{module}.ImageDataOnDisk'))
        self.odom_cls: MagicMock = self.stack.enter_context(patch(f'{module}.OdometryData'))
        self.tf_cls: MagicMock = self.stack.enter_context(patch(f'{module}.TransformationData'))
        self.get_rotation: MagicMock = self.stack.enter_context(
            patch.object(CoordinateFrame, 'get_rotation', side_effect=self._rotation_for))

        # Shared call log, to check that the rectification R is read before undistortion clears it
        self.order: list = []

        self.cam_cls.from_kalibr_stereo.side_effect = self._new_cameras
        self.cam_cls.from_K_mono.side_effect = CameraData.from_K_mono
        self.img_cls.from_ros1_bag.side_effect = self._new_bag_images
        self.img_cls.from_npy_files.side_effect = self._new_depth
        self.img_cls.undistort_imagery_stereo.side_effect = self._undistort
        self.odom_cls.from_txt.side_effect = self._new_txt
        self.odom_cls.from_tum.side_effect = self._new_tum
        self.tf_cls.from_kalibr.side_effect = self._new_kalibr_transform
        self.tf_cls.side_effect = self._new_constructed_transform
        self.left_encoding: object = ImageData.ImageEncoding.Mono8
        self.right_encoding: object = ImageData.ImageEncoding.Mono8
        self._reset()

    def _reset(self) -> None:
        """Clears every recorded call and created mock (used between subTests)."""
        for cls_mock in [self.cam_cls, self.img_cls, self.odom_cls, self.tf_cls, self.get_rotation]:
            cls_mock.reset_mock()
        self.order.clear()
        self.cams: list = []
        self.left_mocks: list = []
        self.right_mocks: list = []
        self.depth_mocks: list = []
        self.txt_odoms: list = []
        self.tum_odoms: list = []
        self.kalibr_tfs: list = []
        self.constructed_tfs: list = []
        self.odom_count: int = 0

    def _rotation_for(self, src: CoordinateFrame, dst: CoordinateFrame) -> np.ndarray:
        """Side effect for CoordinateFrame.get_rotation: a distinct rotation per target frame."""
        angle: float = {CoordinateFrame.FLU: 10.0, CoordinateFrame.UFL: 20.0, CoordinateFrame.FUR: 40.0}[dst]
        return R.from_euler('x', angle, degrees=True).as_matrix()

    def _undistort(self, left_images: object, right_images: object, left: MagicMock, right: MagicMock) -> None:
        """Side effect for ImageDataOnDisk.undistort_imagery_stereo: rectifies each camera's model, as the real one does."""
        self.order.append('undistort')
        for camera in (left, right):
            if isinstance(getattr(camera, 'P', None), np.ndarray):
                camera.K = camera.P[:3, :3].copy()
                camera.D = np.zeros_like(np.asarray(camera.D, dtype=np.float64))
                camera.R = np.eye(3)

    def _new_cameras(self, *args: object, **kwargs: object) -> tuple:
        """Side effect for CameraData.from_kalibr_stereo: (left, right), left with a raw model and its rectified P."""
        left: MagicMock = MagicMock(name='cam_left')
        left.K, left.D, left.width, left.height = self.K_RAW, self.D, self.WIDTH, self.HEIGHT
        left.P = np.hstack([self.K_3X3, np.zeros((3, 1))])
        left.get_R.side_effect = lambda: (self.order.append('get_R'), self.R_RECTIFY)[1]
        right: MagicMock = MagicMock(name='cam_right')
        self.cams.append((left, right))
        return left, right

    def _new_image(self, times: list, encoding: object) -> MagicMock:
        """Mock image stream with the given timestamps and two placeholder images."""
        img: MagicMock = MagicMock()
        img.timestamps = times
        img.images = ['img0', 'img1']
        img.encoding = encoding
        return img

    def _new_bag_images(self, bag: Path, topic: str) -> MagicMock:
        """Side effect for ImageDataOnDisk.from_ros1_bag: left first, then right."""
        if len(self.left_mocks) == len(self.right_mocks):
            img: MagicMock = self._new_image(self.LEFT_TIMES, self.left_encoding)
            self.left_mocks.append(img)
        else:
            img = self._new_image([Decimal('9.9')], self.right_encoding)
            self.right_mocks.append(img)
        return img

    def _new_depth(self, *args: object) -> MagicMock:
        """Side effect for ImageDataOnDisk.from_npy_files."""
        img: MagicMock = self._new_image(self.DEPTH_TIMES, ImageData.ImageEncoding._32FC1)
        self.depth_mocks.append(img)
        return img

    def _new_odom(self) -> MagicMock:
        """Mock trajectory whose timestamps are (10k + 0.5, 10k + 0.75) and x-positions k for the k-th one created."""
        self.odom_count += 1
        base: int = 10 * self.odom_count
        odom: MagicMock = MagicMock()
        odom.timestamps = [Decimal(f'{base}.5'), Decimal(f'{base}.75')]
        odom.positions = np.full((2, 3), float(self.odom_count))
        odom.orientations = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]
        return odom

    def _new_txt(self, *args: object) -> MagicMock:
        """Side effect for OdometryData.from_txt (OpenVINS estimate and ground truth)."""
        odom: MagicMock = self._new_odom()
        self.txt_odoms.append((Path(args[0]).name, odom))
        return odom

    def _new_tum(self, *args: object) -> MagicMock:
        """Side effect for OdometryData.from_tum (ORB-SLAM3 estimate)."""
        odom: MagicMock = self._new_odom()
        self.tum_odoms.append(odom)
        return odom

    def _new_kalibr_transform(self, *args: object) -> MagicMock:
        """Side effect for TransformationData.from_kalibr: H_O_to_I, whose corrected form yields A and B."""
        h_o_to_i: MagicMock = MagicMock(name='H_O_to_I')
        h_o_to_i.child_frame_id = 'cam_child'
        h_o_to_i.frame = 'kalibr_frame'
        corrected: MagicMock = h_o_to_i.apply_transformation_right_side.return_value
        corrected.as_matrix.return_value = self.A
        h_i_to_o: MagicMock = corrected.invert.return_value
        h_i_to_o.as_matrix.return_value = self.B
        h_i_to_o.child_frame_id = 'imu_child'
        h_i_to_o.frame = 'imu_frame'
        h_i_to_o.apply_transformation_right_side.return_value.invert.return_value.as_matrix.return_value = self.C
        self.kalibr_tfs.append(h_o_to_i)
        return h_o_to_i

    def _new_constructed_transform(self, *args: object) -> MagicMock:
        """Side effect for TransformationData(...): records its arguments."""
        tf: MagicMock = MagicMock(name=f'TransformationData{len(self.constructed_tfs)}')
        self.constructed_tfs.append((args, tf))
        return tf

    def _load(self, robots: list, path: str = "/ds/Scenario5", use_lidar: bool = False, use_gt_odom: bool = False,
              skip_images: bool = False, skip_odom: bool = False, skip_ground_truth: bool = False) -> tuple:
        """Calls load_data with explicit flags."""
        return AirMuseumDataLoaderSLAM.load_data(path, robots, use_lidar, use_gt_odom, skip_images, skip_odom,
                                                 skip_ground_truth)

    def _assert_rectified(self, img_data_params: object) -> None:
        """img_data_params is the rectified left camera model (P[:3, :3], no distortion), never the raw Kalibr one."""
        np.testing.assert_array_equal(img_data_params.K, self.K_3X3)
        np.testing.assert_array_equal(img_data_params.D, self.D_RECTIFIED)
        self.assertEqual((img_data_params.width, img_data_params.height), (self.WIDTH, self.HEIGHT))

    def _txt(self, name: str) -> MagicMock:
        """The from_txt odometry created for the named file (exactly one)."""
        matches: list = [odom for file_name, odom in self.txt_odoms if file_name == name]
        self.assertEqual(len(matches), 1)
        return matches[0]


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestAirMuseumLoadData(_AirMuseumFixture):
    """AirMuseumDataLoaderSLAM.load_data with every robotdataprocess reader mocked."""

    def test_ground_robot_images_orbslam_and_extrinsics(self) -> None:
        robot_data, gt = self._load(["robotA"])
        start, end = Decimal('0.0'), None
        left, right = self.cams[0]

        # Calibration and the left/right camera mapping (robots use cam101 as left)
        self.cam_cls.from_kalibr_stereo.assert_called_once_with(
            Path('/ds/sensors/robotA_cameras_calib.yaml'), 'cam1', 'cam0', alpha=0.0)
        self.assertEqual(self.img_cls.from_ros1_bag.mock_calls,
                         [call(Path('/ds/Scenario5/data/robotA/cam101.bag'), '/robotA/cam101/image_raw'),
                          call(Path('/ds/Scenario5/data/robotA/cam100_imu.bag'), '/robotA/cam100/image_raw')])
        self.img_cls.from_npy_files.assert_called_once_with(
            Path('/ds/Scenario5/results/Fast-FoundationStereo/robotA/depth'), 'cam1')

        # Synchronisation, undistortion and cropping, with R read before undistortion
        self.assertEqual(self.cam_cls.align_ImageData_and_CameraData_to_imu_ts.mock_calls,
                         [call([self.left_mocks[0]], left), call([self.right_mocks[0]], right)])
        self.img_cls.crop_to_matched.assert_called_once_with(self.left_mocks[0], self.right_mocks[0], Decimal('0.01'))
        self.img_cls.undistort_imagery_stereo.assert_called_once_with(self.left_mocks[0], self.right_mocks[0],
                                                                      left, right)
        self.assertEqual(self.order, ['get_R', 'undistort'])
        self.assertEqual(self.depth_mocks[0].mock_calls,
                         [call.resize(self.HEIGHT, self.WIDTH), call.set_above_threshold_to_zero(1000.0),
                          call.crop_data(start, end), call.set_lookup_params(SequentialDataLookupParams(time_tol=0.025))])
        self.assertEqual(self.left_mocks[0].mock_calls, [call.crop_data(start, end), call.set_lookup_params(SequentialDataLookupParams(time_tol=0.025))])
        self.assertEqual(self.right_mocks[0].mock_calls, [call.crop_data(start, end)])

        # Image data: left image and depth as loaded, nearest frame within 0.025 s, both with the rectified left model
        params: DataParams = robot_data["robotA"]
        self.assertIs(params._img_data, self.left_mocks[0])
        self.assertIs(params._depth_data, self.depth_mocks[0])
        for img_data, times in ((params._img_data, [1.1, 1.2]), (params._depth_data, [2.1, 2.2])):
            np.testing.assert_array_equal(float_times(img_data), np.array(times))
            self.assertEqual(lookup_params(img_data), SequentialDataLookupParams(time_tol=0.025))
            self.assertEqual(img_data.images, ['img0', 'img1'])
        self._assert_rectified(params.calibration.get_cam_params(CameraType.RGB))
        self._assert_rectified(params.calibration.get_cam_params(CameraType.DEPTH))

        # Extrinsics: kalibr T_cam_imu, corrected from the robot's own axes to FLU
        self.tf_cls.from_kalibr.assert_called_once_with(Path('/ds/sensors/robotA_cameras_calib.yaml'), 'cam1',
                                                        "T_cam_imu", CoordinateFrame.FLU)
        self.assertEqual(self.get_rotation.mock_calls[0], call(CoordinateFrame.FLU, CoordinateFrame.UFL))
        axes_args, axes_tf = self.constructed_tfs[0]
        self.assertEqual((axes_args[0], axes_args[1], axes_args[4]), ('cam_child', 'cam_child', 'kalibr_frame'))
        np.testing.assert_array_equal(axes_args[2], np.zeros(3))
        np.testing.assert_allclose(axes_args[3], R.from_euler('x', 20, degrees=True).as_quat())
        self.kalibr_tfs[0].apply_transformation_right_side.assert_called_once_with(axes_tf)
        np.testing.assert_array_equal(params.calibration.T_OPT_to_GTF, self.A)

        # ORB-SLAM3 odometry, re-targeted from the rectified camera to the IMU
        self.odom_cls.from_tum.assert_called_once_with(
            Path('/ds/Scenario5/results/ORB-SLAM3/robotA/f_airmuseum_robotA_rgbd_inertial.txt'),
            "world", "imu", CoordinateFrame.RDF)
        rect_args, rect_tf = self.constructed_tfs[1]
        self.assertEqual((rect_args[0], rect_args[1], rect_args[4]), ('imu_child', 'imu_childR', 'imu_frame'))
        np.testing.assert_array_equal(rect_args[2], np.zeros(3))
        np.testing.assert_allclose(rect_args[3], R.from_matrix(self.R_RECTIFY.T).as_quat())
        h_i_to_o: MagicMock = self.kalibr_tfs[0].apply_transformation_right_side.return_value.invert.return_value
        h_i_to_o.apply_transformation_right_side.assert_called_once_with(rect_tf)
        odom: MagicMock = self.tum_odoms[0]
        self.assertEqual(odom.mock_calls[0], call.to_coordinate_frame(CoordinateFrame.FLU,
                                                                      transform_type=TransformType.ROTATION))
        self.assertEqual(odom.mock_calls[1][0], 'apply_transformation_right_side')
        np.testing.assert_array_equal(odom.mock_calls[1][1][0], self.C)
        self.assertEqual(odom.mock_calls[2:], [call.crop_data(start, end), call.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=10000.0))])

        # Pose: estimated odometry, interpolated; mapping post-multiplies H_I_to_O onto it for camera poses
        pose = params._pose_data
        self.assertIs(pose, odom)
        np.testing.assert_array_equal(float_times(pose), np.array([10.5, 10.75]))
        np.testing.assert_array_equal(params.calibration.T_O_to_OPT, self.B)
        self.assertEqual(lookup_params(pose), SequentialDataLookupParams(interp=True, time_tol=10000.0))

        # Ground truth
        self.odom_cls.from_txt.assert_called_once_with(
            Path('/ds/Scenario5/data/robotA/body_stamped_groundtruth.txt'), 'world', 'imu', CoordinateFrame.NONE,
            True, [0, 1, 2, 3, 7, 4, 5, 6])
        gt_odom: MagicMock = self._txt('body_stamped_groundtruth.txt')
        self.assertEqual(gt_odom.mock_calls, [call.redefine_local_axes(CoordinateFrame.UFL, CoordinateFrame.FLU),
                                              call.crop_data(start, end), call.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=0.1))])
        self.assertEqual(list(gt.keys()), ["robotA"])
        self.assertIs(gt["robotA"], gt_odom)
        np.testing.assert_array_equal(float_times(gt["robotA"]), np.array([20.5, 20.75]))

        # DataParams
        self.assertEqual(list(robot_data.keys()), ["robotA"])
        self._assert_rectified(params.calibration.get_cam_params(CameraType.RGB))
        self.assertEqual(params.dt, 1 / 6)
        self.assertIsNone(params._lidar_data)
        self.assertIsNone(params.calibration.T_base_lidar)

    def test_drone_cameras_and_openvins(self) -> None:
        robot_data, _ = self._load(["drone"])

        # The drone uses cam100 as left
        self.cam_cls.from_kalibr_stereo.assert_called_once_with(
            Path('/ds/sensors/drone_cameras_calib.yaml'), 'cam0', 'cam1', alpha=0.0)
        self.assertEqual(self.img_cls.from_ros1_bag.mock_calls,
                         [call(Path('/ds/Scenario5/data/drone/cam100_imu.bag'), '/drone/cam100/image_raw'),
                          call(Path('/ds/Scenario5/data/drone/cam101.bag'), '/drone/cam101/image_raw')])
        self.img_cls.from_npy_files.assert_called_once_with(
            Path('/ds/Scenario5/results/Fast-FoundationStereo/drone/depth'), 'cam0')
        self.tf_cls.from_kalibr.assert_called_once_with(Path('/ds/sensors/drone_cameras_calib.yaml'), 'cam0',
                                                        "T_cam_imu", CoordinateFrame.FLU)

        # OpenVINS estimate instead of ORB-SLAM3, with no rectification re-targeting
        self.odom_cls.from_tum.assert_not_called()
        self.assertIn(call(Path('/ds/Scenario5/results/OpenVINS/drone/ov_estimate.txt'), "world", "imu",
                           CoordinateFrame.FLU, True, [0, 5, 6, 7, 4, 1, 2, 3]), self.odom_cls.from_txt.mock_calls)
        vins: MagicMock = self._txt('ov_estimate.txt')
        self.assertEqual(vins.mock_calls, [call.redefine_local_axes(CoordinateFrame.FLU, CoordinateFrame.FLU),
                                           call.crop_data(Decimal('0.0'), None),
                                           call.set_lookup_params(SequentialDataLookupParams(interp=True,
                                                                                             time_tol=10000.0))])
        self.assertEqual(len(self.constructed_tfs), 1)
        np.testing.assert_array_equal(float_times(robot_data["drone"]._pose_data), np.array([10.5, 10.75]))

    def test_every_robot_axes_correction(self) -> None:
        for robot in self.ROBOTS:
            with self.subTest(robot=robot):
                self._reset()
                self._load([robot])
                self.assertEqual(self.get_rotation.mock_calls[0], call(CoordinateFrame.FLU, self.FRAMES[robot]))
                expected_angle: float = {CoordinateFrame.FLU: 10.0, CoordinateFrame.UFL: 20.0,
                                         CoordinateFrame.FUR: 40.0}[self.FRAMES[robot]]
                np.testing.assert_allclose(self.constructed_tfs[0][0][3],
                                           R.from_euler('x', expected_angle, degrees=True).as_quat())
                self.assertEqual(self._txt('body_stamped_groundtruth.txt').mock_calls[0],
                                 call.redefine_local_axes(self.FRAMES[robot], CoordinateFrame.FLU))

    def test_lidar_raises_before_reading(self) -> None:
        with self.assertRaisesRegex(ValueError, "LiDAR"):
            self._load(["robotA"], use_lidar=True)
        for reader in (self.cam_cls.from_kalibr_stereo, self.img_cls.from_ros1_bag, self.odom_cls.from_txt,
                       self.odom_cls.from_tum, self.tf_cls.from_kalibr):
            reader.assert_not_called()

    def test_encoding_asserts(self) -> None:
        cases: dict = {'left/right mismatch': (ImageData.ImageEncoding.Mono8, ImageData.ImageEncoding.RGB8),
                       'both not Mono8': (ImageData.ImageEncoding.RGB8, ImageData.ImageEncoding.RGB8)}
        for name, (left_encoding, right_encoding) in cases.items():
            with self.subTest(case=name):
                self._reset()
                self.left_encoding, self.right_encoding = left_encoding, right_encoding
                with self.assertRaises(AssertionError):
                    self._load(["robotA"])

    def test_skip_images(self) -> None:
        robot_data, _ = self._load(["robotA"], skip_images=True)
        self.img_cls.from_ros1_bag.assert_not_called()
        self.img_cls.from_npy_files.assert_not_called()
        self.img_cls.undistort_imagery_stereo.assert_not_called()
        self.cam_cls.align_ImageData_and_CameraData_to_imu_ts.assert_not_called()
        params: DataParams = robot_data["robotA"]
        self.assertIsNone(params._img_data)
        self.assertIsNone(params._depth_data)

        # Calibration is still read, and the rectification still feeds the ORB-SLAM3 re-targeting
        self.cam_cls.from_kalibr_stereo.assert_called_once()
        self.assertEqual(self.order, ['get_R'])
        np.testing.assert_allclose(self.constructed_tfs[1][0][3], R.from_matrix(self.R_RECTIFY.T).as_quat())
        self._assert_rectified(params.calibration.get_cam_params(CameraType.RGB))

    def test_ground_truth_and_gt_odom_flags(self) -> None:
        # (skip_ground_truth, use_gt_odom, skip_odom) -> (gt loaded, gt returned, pose source)
        cases: dict = {
            (False, False, False): (True, True, 'estimate'),
            (True, False, False): (False, False, 'estimate'),
            (True, True, False): (True, False, 'gt'),
            (True, True, True): (False, False, None),
            (False, True, False): (True, True, 'gt'),
            (False, False, True): (True, True, None),
        }
        for (skip_gt, use_gt_odom, skip_odom), (gt_loaded, gt_returned, pose_source) in cases.items():
            with self.subTest(skip_ground_truth=skip_gt, use_gt_odom=use_gt_odom, skip_odom=skip_odom):
                self._reset()
                robot_data, gt = self._load(["robotA"], use_gt_odom=use_gt_odom, skip_odom=skip_odom,
                                            skip_ground_truth=skip_gt)
                gt_files: list = [name for name, _ in self.txt_odoms if name == 'body_stamped_groundtruth.txt']
                self.assertEqual(len(gt_files), int(gt_loaded))
                self.assertEqual("robotA" in gt, gt_returned)

                # The estimate is read only when odometry is wanted and not taken from ground truth
                estimate_read: bool = not skip_odom and not use_gt_odom
                self.assertEqual(self.odom_cls.from_tum.call_count, int(estimate_read))
                pose = robot_data["robotA"]._pose_data
                if pose_source is None:
                    self.assertIsNone(pose)
                else:
                    source: MagicMock = self._txt('body_stamped_groundtruth.txt') if pose_source == 'gt' \
                        else self.tum_odoms[0]
                    np.testing.assert_array_equal(pose.positions, np.asarray(source.positions))
                    np.testing.assert_array_equal(robot_data["robotA"].calibration.T_O_to_OPT, self.B)
                    self.assertEqual(lookup_params(pose), SequentialDataLookupParams(interp=True, time_tol=10000.0))

                    # A ground-truth pose source is a copy, so the ground truth keeps its own lookup params
                    self.assertEqual(pose is source, pose_source == 'estimate')
                    if gt_returned:
                        self.assertEqual(lookup_params(gt["robotA"]), SequentialDataLookupParams(interp=True, time_tol=0.1))

    def test_multiple_robots_order_and_empty(self) -> None:
        robot_data, gt = self._load(["robotC", "drone", "robotB"])
        self.assertEqual(list(robot_data.keys()), ["robotC", "drone", "robotB"])
        self.assertEqual(list(gt.keys()), ["robotC", "drone", "robotB"])
        self.assertEqual([c.args[0] for c in self.cam_cls.from_kalibr_stereo.mock_calls],
                         [Path(f'/ds/sensors/{r}_cameras_calib.yaml') for r in ["robotC", "drone", "robotB"]])

        self._reset()
        self.assertEqual(self._load([]), ({}, {}))
        self.cam_cls.from_kalibr_stereo.assert_not_called()

    def test_every_scenario_crops_from_zero(self) -> None:
        for scenario in ("Scenario3", "Scenario4", "Scenario5"):
            with self.subTest(scenario=scenario):
                self._reset()
                self._load(["robotB"], path=f"/ds/{scenario}")
                self.assertEqual(self.left_mocks[0].mock_calls, [call.crop_data(Decimal('0.0'), None),
                                                                 call.set_lookup_params(SequentialDataLookupParams(time_tol=0.025))])

    def test_unknown_version_and_robot_raise(self) -> None:
        with self.assertRaises(KeyError):
            self._load(["robotA"], path="/ds/Scenario9")
        with self.assertRaises(KeyError):
            self._load(["robotZ"])

    def test_class_constants_lock(self) -> None:
        self.assertEqual(AirMuseumDataLoaderSLAM.MAX_VALID_DEPTH_M, 1000.0)
        expected_crops: dict = {scenario: {robot: (Decimal('0.0'), None) for robot in self.ROBOTS}
                                for scenario in ("Scenario3", "Scenario4", "Scenario5")}
        self.assertEqual(AirMuseumDataLoaderSLAM.CROP_TIMES, expected_crops)
        self.assertEqual(AirMuseumDataLoaderSLAM.ROBOT_LEFT_CAM,
                         {'drone': 'cam100', 'robotA': 'cam101', 'robotB': 'cam101', 'robotC': 'cam101'})
        self.assertEqual(AirMuseumDataLoaderSLAM.CAM_ID_TO_CALIB_NAME, {'cam100': 'cam0', 'cam101': 'cam1'})
        self.assertEqual(AirMuseumDataLoaderSLAM.CAM_ID_TO_BAG_NAME,
                         {'cam100': 'cam100_imu.bag', 'cam101': 'cam101.bag'})
        self.assertEqual(AirMuseumDataLoaderSLAM.NAME_TO_FRAME_MAP, self.FRAMES)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestAirMuseumHelpers(_AirMuseumFixture):
    """get_calibration, get_gt_pose and load_sensor_streams on their own: each reads only what it returns."""

    def test_get_calibration_reads_only_kalibr(self) -> None:
        cases: dict = {"drone": ('cam0', 'cam1'), "robotA": ('cam1', 'cam0')}
        for robot, (left_calib, right_calib) in cases.items():
            with self.subTest(robot=robot):
                self._reset()
                calibration = AirMuseumDataLoaderSLAM.get_calibration("/ds/Scenario5", robot)
                calib_path: Path = Path(f'/ds/sensors/{robot}_cameras_calib.yaml')
                self.cam_cls.from_kalibr_stereo.assert_called_once_with(calib_path, left_calib, right_calib,
                                                                       alpha=0.0)
                self.tf_cls.from_kalibr.assert_called_once_with(calib_path, left_calib, "T_cam_imu",
                                                                CoordinateFrame.FLU)

                # The rectified left camera model, the axes-corrected extrinsic and its inverse
                self._assert_rectified(calibration.get_cam_params(CameraType.RGB))
                np.testing.assert_array_equal(calibration.T_OPT_to_GTF, self.A)
                np.testing.assert_array_equal(calibration.T_O_to_OPT, self.B)
                self.assertIsNone(calibration.T_base_lidar)
                self.assertIs(calibration.get_cam_params(CameraType.DEPTH), calibration.get_cam_params(CameraType.RGB))

                # No sensor streams are read
                self.img_cls.from_ros1_bag.assert_not_called()
                self.img_cls.from_npy_files.assert_not_called()
                self.odom_cls.from_txt.assert_not_called()
                self.odom_cls.from_tum.assert_not_called()

    def test_get_gt_pose_every_robot(self) -> None:
        for robot in self.ROBOTS:
            with self.subTest(robot=robot):
                self._reset()
                gt = AirMuseumDataLoaderSLAM.get_gt_pose("/ds/Scenario3", robot)
                self.odom_cls.from_txt.assert_called_once_with(
                    Path(f'/ds/Scenario3/data/{robot}/body_stamped_groundtruth.txt'), 'world', 'imu',
                    CoordinateFrame.NONE, True, [0, 1, 2, 3, 7, 4, 5, 6])
                self.assertEqual(self._txt('body_stamped_groundtruth.txt').mock_calls,
                                 [call.redefine_local_axes(self.FRAMES[robot], CoordinateFrame.FLU),
                                  call.crop_data(Decimal('0.0'), None), call.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=0.1))])
                self.assertIs(gt, self._txt('body_stamped_groundtruth.txt'))
                np.testing.assert_array_equal(float_times(gt), np.array([10.5, 10.75]))
                for reader in (self.cam_cls.from_kalibr_stereo, self.img_cls.from_ros1_bag, self.tf_cls.from_kalibr,
                               self.odom_cls.from_tum):
                    reader.assert_not_called()

    def test_load_sensor_streams_ground_robot(self) -> None:
        left, depth, lidar, odom = AirMuseumDataLoaderSLAM.load_sensor_streams("/ds/Scenario5", "robotA", False, False)
        self.assertIs(left, self.left_mocks[0])
        self.assertIs(depth, self.depth_mocks[0])
        self.assertIsNone(lidar)
        self.assertIs(odom, self.tum_odoms[0])

        # Same image pipeline as load_data, with R read before undistortion
        self.assertEqual(self.order, ['get_R', 'undistort'])
        self.assertEqual(self.depth_mocks[0].mock_calls,
                         [call.resize(self.HEIGHT, self.WIDTH), call.set_above_threshold_to_zero(1000.0),
                          call.crop_data(Decimal('0.0'), None)])

        # ORB-SLAM3 estimate, re-targeted with the rectification
        np.testing.assert_allclose(self.constructed_tfs[1][0][3], R.from_matrix(self.R_RECTIFY.T).as_quat())
        self.assertEqual(odom.mock_calls[0][0], 'to_coordinate_frame')
        np.testing.assert_array_equal(odom.mock_calls[1][1][0], self.C)
        self.assertEqual(odom.mock_calls[2:], [call.crop_data(Decimal('0.0'), None)])
        self.odom_cls.from_txt.assert_not_called()

    def test_load_sensor_streams_drone_openvins(self) -> None:
        _, _, _, odom = AirMuseumDataLoaderSLAM.load_sensor_streams("/ds/Scenario5", "drone", False, False)
        self.assertIs(odom, self._txt('ov_estimate.txt'))
        self.odom_cls.from_tum.assert_not_called()

    def test_load_sensor_streams_flags(self) -> None:
        # (use_gt_odom, skip_images, skip_odom) -> expected odom source
        cases: dict = {(True, False, False): 'gt', (False, False, True): None, (True, False, True): None,
                       (False, True, False): 'estimate'}
        for (use_gt_odom, skip_images, skip_odom), source in cases.items():
            with self.subTest(use_gt_odom=use_gt_odom, skip_images=skip_images, skip_odom=skip_odom):
                self._reset()
                left, depth, lidar, odom = AirMuseumDataLoaderSLAM.load_sensor_streams(
                    "/ds/Scenario5", "robotA", False, use_gt_odom, skip_images=skip_images, skip_odom=skip_odom)
                self.assertIsNone(lidar)
                if skip_images:
                    self.assertIsNone(left)
                    self.assertIsNone(depth)
                    self.img_cls.from_ros1_bag.assert_not_called()
                else:
                    self.assertIs(left, self.left_mocks[0])
                if source is None:
                    self.assertIsNone(odom)
                elif source == 'gt':
                    self.assertIs(odom, self._txt('body_stamped_groundtruth.txt'))
                    self.odom_cls.from_tum.assert_not_called()
                else:
                    self.assertIs(odom, self.tum_odoms[0])

    def test_load_sensor_streams_lidar_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "LiDAR"):
            AirMuseumDataLoaderSLAM.load_sensor_streams("/ds/Scenario5", "robotA", True, False)
        self.cam_cls.from_kalibr_stereo.assert_not_called()


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestAirMuseumGetPath(unittest.TestCase):
    """AirMuseumDataLoaderSLAM.get_path."""

    def test_path(self) -> None:
        self.assertEqual(AirMuseumDataLoaderSLAM.get_path("Scenario4", "/home/u"),
                         Path('/home/u/data/AirMuseum_dataset/Scenario4'))


if __name__ == "__main__":
    unittest.main()
