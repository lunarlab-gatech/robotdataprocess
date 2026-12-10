from decimal import Decimal
import matplotlib
import numpy as np
import os
from pathlib import Path
from robotdataprocess.data_types.CameraData import CameraData
from robotdataprocess.data_types.Data import ROSMsgLibType
from robotdataprocess.data_types.ImageData.ImageData import ImageData
from robotdataprocess.data_types.ImageData.ImageDataInMemory import ImageDataInMemory
from robotdataprocess.ros.Ros2BagWrapper import Ros2BagWrapper
from rosbags.typesys import Stores, get_typestore
import tempfile
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
import unittest
from unittest import mock
import yaml

GOLDEN_PATH = Path(__file__).parent / 'files' / 'sensor_lock' / 'camera_stereo_golden.npz'
T_RIGHT_LEFT = [[0.9998, 0.0150, -0.0130, -0.1200],
                [-0.0149, 0.9999, 0.0040, 0.0030],
                [0.0131, -0.0038, 0.9999, -0.0010],
                [0.0, 0.0, 0.0, 1.0]]
RADTAN_D0 = [-0.12, 0.05, 0.001, -0.002]
RADTAN_D1 = [-0.11, 0.045, -0.0015, 0.0008]
EQUI_D0 = [0.02, -0.01, 0.003, -0.001]
EQUI_D1 = [0.015, -0.008, 0.002, -0.0005]


def make_kalibr_stereo_dict(model: str, d0: List[float], d1: List[float]) -> Dict[str, Any]:
    """Build a kalibr-style stereo dict with T_cn_cnm1 on cam1 (64x48 pinhole cameras)."""
    cam0: Dict[str, Any] = {'camera_model': 'pinhole', 'distortion_model': model,
                            'intrinsics': [61.5, 60.25, 31.75, 23.5], 'distortion_coeffs': d0,
                            'resolution': [64, 48]}
    cam1: Dict[str, Any] = {'camera_model': 'pinhole', 'distortion_model': model,
                            'intrinsics': [60.75, 61.0, 32.5, 24.25], 'distortion_coeffs': d1,
                            'resolution': [64, 48], 'timeshift_cam_imu': 0.0125, 'T_cn_cnm1': T_RIGHT_LEFT}
    return {'cam0': cam0, 'cam1': cam1}


def _make_cam(**overrides: Any) -> CameraData:
    """Build an asymmetric CameraData, with any constructor argument overridden."""
    kwargs: Dict[str, Any] = dict(frame_id='cam', width=64, height=48,
                                  distortion_model=CameraData.DistortionModel.RADIAL_TANGENTIAL,
                                  camera_model=CameraData.CameraModel.PINHOLE, timeshift_cam_imu=0.25,
                                  K=[[61.5, 0.0, 31.75], [0.0, 60.25, 23.5], [0.0, 0.0, 1.0]],
                                  D=[-0.12, 0.05, 0.001, -0.002, 0.01],
                                  R=[[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
                                  P=[[59.0, 0.0, 31.0, -4.5], [0.0, 58.0, 23.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    kwargs.update(overrides)
    return CameraData(**kwargs)


class FakeRosMsg:
    """Plain attribute bag standing in for an rclpy/rospy message class."""

    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)


class FakeRclpyTime:
    """Stand-in for rclpy.time.Time whose to_msg() exposes the constructor arguments."""

    seconds: int
    nanoseconds: int

    def __init__(self, seconds: int, nanoseconds: int) -> None:
        self.seconds = seconds
        self.nanoseconds = nanoseconds

    def to_msg(self) -> tuple:
        """Return a tagged (seconds, nanoseconds) tuple."""
        return ('rclpy_stamp', self.seconds, self.nanoseconds)


def make_fake_ros_importer(msg_names: List[Tuple[str, str]]) -> mock.MagicMock:
    """
    Build a ModuleImporter mock: ``msg_names`` and std_msgs Header resolve to FakeRosMsg, rclpy Time to
    FakeRclpyTime, and ``rospy.Time(secs, nsecs)`` returns a tagged tuple.
    """
    attrs: Dict[Tuple[str, str], Any] = {('std_msgs.msg', 'Header'): FakeRosMsg, ('rclpy.time', 'Time'): FakeRclpyTime}
    for name in msg_names:
        attrs[name] = FakeRosMsg
    importer = mock.MagicMock()
    importer.get_module_attribute.side_effect = lambda mod, attr: attrs[(mod, attr)]
    rospy = SimpleNamespace(Time=lambda secs, nsecs: ('rospy_stamp', secs, nsecs))
    importer.get_module.side_effect = lambda name: {'rospy': rospy}[name]
    return importer


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestCameraDataLock(unittest.TestCase):
    """Locks current behaviour of CameraData paths not covered by test_CameraData.py."""

    golden: Dict[str, np.ndarray]
    tmpdir: tempfile.TemporaryDirectory

    def setUp(self) -> None:
        matplotlib.use('Agg')
        self.golden = dict(np.load(GOLDEN_PATH))
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _write_yaml(self, data: Dict[str, Any]) -> Path:
        """Dump ``data`` to a YAML file in the temp dir and return its path."""
        path: Path = Path(self.tmpdir.name) / 'kalibr.yaml'
        path.write_text(yaml.safe_dump(data))
        return path

    # ============================== Enums ==============================

    def test_to_ros_str_equidistant_raises(self):
        """EQUIDISTANT has no ROS string."""
        with self.assertRaisesRegex(NotImplementedError, "EQUIDISTANT has no ROS string mapping"):
            CameraData.DistortionModel.to_ros_str(CameraData.DistortionModel.EQUIDISTANT)

    def test_from_kalibr_str_canonicalisation(self):
        """Case and underscores are normalised; unknown strings raise."""
        DM = CameraData.DistortionModel
        self.assertIs(DM.from_kalibr_str('Radial_Tangential'), DM.RADIAL_TANGENTIAL)
        self.assertIs(DM.from_kalibr_str('EQUIDISTANT'), DM.EQUIDISTANT)
        self.assertIs(DM.from_kalibr_str('equidistant'), DM.EQUIDISTANT)
        with self.assertRaisesRegex(NotImplementedError, "'equi_distant' is not supported"):
            DM.from_kalibr_str('equi_distant')
        self.assertIs(CameraData.CameraModel.from_kalibr_str('PinHole'), CameraData.CameraModel.PINHOLE)

    # ======================== Basic object methods ========================

    def test_invalidate_cache_is_noop(self):
        """_invalidate_cache returns None and leaves the object unchanged."""
        cam = _make_cam()
        reference = _make_cam()
        self.assertIsNone(cam._invalidate_cache())
        self.assertEqual(cam, reference)

    def test_eq_each_field(self):
        """Each compared field makes __eq__ False when it alone differs."""
        base = _make_cam()
        self.assertTrue(base == _make_cam())
        self.assertIs(base.__eq__(object()), NotImplemented)
        self.assertFalse(base == _make_cam(frame_id='other'))
        self.assertFalse(base == _make_cam(width=65))
        self.assertFalse(base == _make_cam(height=49))
        self.assertFalse(base == _make_cam(distortion_model=CameraData.DistortionModel.EQUIDISTANT))
        self.assertFalse(base == _make_cam(timeshift_cam_imu=0.26))

        # CameraModel has a single member, so swap in a sentinel to differ
        other_cam_model = _make_cam()
        other_cam_model.camera_model = 'not_pinhole'
        self.assertFalse(base == other_cam_model)

        # Timestamps are compared by the parent
        other_ts = _make_cam()
        other_ts.timestamps = np.array([Decimal('1')])
        self.assertFalse(base == other_ts)

        # Each matrix differing in one entry
        for name in ['K', 'D', 'R', 'P']:
            other = _make_cam()
            arr: np.ndarray = getattr(other, name)
            arr.flat[-1] += 1e-9
            self.assertFalse(base == other, msg=name)

    def test_get_R_returns_independent_copy(self):
        """get_R equals R but mutating it does not change the camera."""
        cam = _make_cam()
        R_copy = cam.get_R()
        np.testing.assert_array_equal(R_copy, np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]))
        R_copy[0, 0] = 5.0
        self.assertEqual(cam.R[0, 0], 1.0)

    # ======================= _compute_undistorted_K_mono =======================

    def test_compute_undistorted_K_unsupported_raises(self):
        """A distortion model that is neither supported member raises."""
        fake_model = mock.MagicMock(spec=CameraData.DistortionModel)
        with self.assertRaisesRegex(NotImplementedError, "Undistortion does not support distortion model"):
            CameraData._compute_undistorted_K_mono(np.eye(3), np.zeros(5), np.eye(3), (64, 48), fake_model, 0.0)

    def test_from_user_mono_equidistant_explicit(self):
        """Explicit EQUIDISTANT model uses the fisheye new-K estimate (golden) and keeps K/D/R."""
        cam = CameraData.from_user_mono('c', 64, 48, 61.5, 60.25, 31.75, 23.5,
                                        distortion_model=CameraData.DistortionModel.EQUIDISTANT,
                                        camera_model=CameraData.CameraModel.PINHOLE,
                                        D=np.array(EQUI_D0), alpha=0.5)
        self.assertIs(cam.distortion_model, CameraData.DistortionModel.EQUIDISTANT)
        np.testing.assert_array_equal(cam.P, self.golden['equi_mono_P'])
        np.testing.assert_array_equal(cam.D, np.array(EQUI_D0))
        np.testing.assert_array_equal(cam.R, np.eye(3))
        np.testing.assert_array_equal(cam.K, np.array([[61.5, 0.0, 31.75], [0.0, 60.25, 23.5], [0.0, 0.0, 1.0]]))

        # Independent check: P's fourth column is zero and bottom row is [0, 0, 1, 0]
        np.testing.assert_array_equal(cam.P[:, 3], np.zeros(3))
        np.testing.assert_array_equal(cam.P[2], np.array([0.0, 0.0, 1.0, 0.0]))

    def test_from_user_mono_radtan_alpha_golden(self):
        """RADIAL_TANGENTIAL with non-zero distortion and alpha pins P exactly."""
        cam = CameraData.from_user_mono('c', 64, 48, 61.5, 60.25, 31.75, 23.5,
                                        D=[-0.12, 0.05, 0.001, -0.002, 0.01], alpha=0.25)
        np.testing.assert_array_equal(cam.P, self.golden['radtan_mono_P'])

        # Independent check: zero distortion with alpha=0 keeps P's intrinsics equal to K
        cam_zero = CameraData.from_user_mono('c', 64, 48, 61.5, 60.25, 31.75, 23.5)
        np.testing.assert_allclose(cam_zero.P[:3, :3], cam_zero.K, atol=1e-9)

    # ============================ from_kalibr_stereo ============================

    def test_from_kalibr_stereo_radtan(self):
        """Radtan stereo pins R/P goldens and keeps per-camera K, D, timeshift and frame ids."""
        path = self._write_yaml(make_kalibr_stereo_dict('radial-tangential', RADTAN_D0, RADTAN_D1))
        left, right = CameraData.from_kalibr_stereo(path)
        np.testing.assert_array_equal(left.R, self.golden['radtan_R_left'])
        np.testing.assert_array_equal(right.R, self.golden['radtan_R_right'])
        np.testing.assert_array_equal(left.P, self.golden['radtan_P_left'])
        np.testing.assert_array_equal(right.P, self.golden['radtan_P_right'])
        self.assertEqual((left.frame_id, right.frame_id), ('cam0', 'cam1'))
        self.assertEqual((left.width, left.height, right.width, right.height), (64, 48, 64, 48))
        self.assertEqual((left.timeshift_cam_imu, right.timeshift_cam_imu), (0.0, 0.0125))
        np.testing.assert_array_equal(left.K, np.array([[61.5, 0.0, 31.75], [0.0, 60.25, 23.5], [0.0, 0.0, 1.0]]))
        np.testing.assert_array_equal(right.K, np.array([[60.75, 0.0, 32.5], [0.0, 61.0, 24.25], [0.0, 0.0, 1.0]]))
        np.testing.assert_array_equal(left.D, np.array(RADTAN_D0))
        np.testing.assert_array_equal(right.D, np.array(RADTAN_D1))

        # Independent checks: rectifying rotations are orthonormal and P_right encodes the baseline
        np.testing.assert_allclose(left.R @ left.R.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(right.R @ right.R.T, np.eye(3), atol=1e-12)
        t = np.array(T_RIGHT_LEFT)[:3, 3]
        self.assertAlmostEqual(right.P[0, 3], right.P[0, 0] * (right.R @ t)[0], places=9)
        self.assertEqual(left.P[0, 3], 0.0)

    def test_from_kalibr_stereo_alpha_changes_P(self):
        """alpha is forwarded to stereoRectify (alpha=1 golden differs from alpha=0)."""
        path = self._write_yaml(make_kalibr_stereo_dict('radial-tangential', RADTAN_D0, RADTAN_D1))
        left, right = CameraData.from_kalibr_stereo(path, alpha=1.0)
        np.testing.assert_array_equal(left.P, self.golden['radtan_a1_P_left'])
        np.testing.assert_array_equal(right.P, self.golden['radtan_a1_P_right'])
        self.assertLess(left.P[0, 0], self.golden['radtan_P_left'][0, 0])

    def test_from_kalibr_stereo_custom_names_and_T_on_left(self):
        """With T_cn_cnm1 only on the left camera, its inverse is used (matches the right-T result)."""
        data = make_kalibr_stereo_dict('radial-tangential', RADTAN_D0, RADTAN_D1)
        T_left = data['cam1'].pop('T_cn_cnm1')
        data['cam0']['T_cn_cnm1'] = np.linalg.inv(np.array(T_left)).tolist()
        renamed: Dict[str, Any] = {'camL': data['cam0'], 'camR': data['cam1']}
        path = self._write_yaml(renamed)
        left, right = CameraData.from_kalibr_stereo(path, cam_left_name='camL', cam_right_name='camR')
        self.assertEqual((left.frame_id, right.frame_id), ('camL', 'camR'))
        np.testing.assert_allclose(left.R, self.golden['radtan_R_left'], atol=1e-9)
        np.testing.assert_allclose(right.P, self.golden['radtan_P_right'], atol=1e-7)

    def test_from_kalibr_stereo_missing_T_raises(self):
        """No T_cn_cnm1 on either camera raises KeyError."""
        data = make_kalibr_stereo_dict('radial-tangential', RADTAN_D0, RADTAN_D1)
        del data['cam1']['T_cn_cnm1']
        path = self._write_yaml(data)
        with self.assertRaisesRegex(KeyError, "'T_cn_cnm1' not found in 'cam1' or 'cam0'"):
            CameraData.from_kalibr_stereo(path)

    def test_from_kalibr_stereo_missing_camera_raises(self):
        """A missing right camera raises KeyError."""
        path = self._write_yaml(make_kalibr_stereo_dict('radial-tangential', RADTAN_D0, RADTAN_D1))
        with self.assertRaises(KeyError):
            CameraData.from_kalibr_stereo(path, cam_right_name='cam7')

    def test_from_kalibr_stereo_mismatched_distortion_raises(self):
        """Different distortion models raise NotImplementedError."""
        data = make_kalibr_stereo_dict('radial-tangential', RADTAN_D0, RADTAN_D1)
        data['cam1']['distortion_model'] = 'equidistant'
        path = self._write_yaml(data)
        with self.assertRaisesRegex(NotImplementedError, "share a distortion model"):
            CameraData.from_kalibr_stereo(path)

    def test_from_kalibr_stereo_mismatched_resolution_raises(self):
        """A width-only or height-only mismatch raises ValueError."""
        for res in ([65, 48], [64, 47]):
            data = make_kalibr_stereo_dict('radial-tangential', RADTAN_D0, RADTAN_D1)
            data['cam1']['resolution'] = res
            path = self._write_yaml(data)
            with self.assertRaisesRegex(ValueError, "share a resolution, got 64x48 and"):
                CameraData.from_kalibr_stereo(path)

    def test_from_kalibr_stereo_mismatched_camera_model_raises(self):
        """Different camera models raise (only expressible by patching the per-camera parser)."""
        K = np.eye(3)
        DM = CameraData.DistortionModel.RADIAL_TANGENTIAL
        results = [(K, np.zeros(4), 64, 48, DM, CameraData.CameraModel.PINHOLE, 0.0),
                   (K, np.zeros(4), 64, 48, DM, 'other_model', 0.0)]
        path = self._write_yaml(make_kalibr_stereo_dict('radial-tangential', RADTAN_D0, RADTAN_D1))
        with mock.patch.object(CameraData, '_load_kalibr_cam', side_effect=results):
            with self.assertRaisesRegex(NotImplementedError, "share a camera model"):
                CameraData.from_kalibr_stereo(path)

    def test_from_kalibr_stereo_unsupported_distortion_raises(self):
        """A shared but unsupported distortion model raises NotImplementedError."""
        fake_model = mock.MagicMock(spec=CameraData.DistortionModel)
        row = (np.eye(3), np.zeros(4), 64, 48, fake_model, CameraData.CameraModel.PINHOLE, 0.0)
        path = self._write_yaml(make_kalibr_stereo_dict('radial-tangential', RADTAN_D0, RADTAN_D1))
        with mock.patch.object(CameraData, '_load_kalibr_cam', side_effect=[row, row]):
            with self.assertRaisesRegex(NotImplementedError, "does not support distortion model"):
                CameraData.from_kalibr_stereo(path)

    def test_from_kalibr_stereo_equidistant(self):
        """Equidistant stereo uses fisheye.stereoRectify (golden R/P, model kept)."""
        path = self._write_yaml(make_kalibr_stereo_dict('equidistant', EQUI_D0, EQUI_D1))
        left, right = CameraData.from_kalibr_stereo(path, alpha=0.5)
        self.assertIs(left.distortion_model, CameraData.DistortionModel.EQUIDISTANT)
        self.assertIs(right.distortion_model, CameraData.DistortionModel.EQUIDISTANT)
        np.testing.assert_array_equal(left.R, self.golden['equi_R_left'])
        np.testing.assert_array_equal(right.R, self.golden['equi_R_right'])
        np.testing.assert_array_equal(left.P, self.golden['equi_P_left'])
        np.testing.assert_array_equal(right.P, self.golden['equi_P_right'])
        np.testing.assert_array_equal(right.D, np.array(EQUI_D1))
        t = np.array(T_RIGHT_LEFT)[:3, 3]
        self.assertAlmostEqual(right.P[0, 3], right.P[0, 0] * (right.R @ t)[0], places=9)

    # ================================ _from_bag ================================

    def test_from_ros2_bag_explicit_camera_model(self):
        """An explicitly passed camera_model is used instead of the PINHOLE default."""
        typestore = get_typestore(Stores.ROS2_HUMBLE)
        CameraInfoMsg = typestore.types['sensor_msgs/msg/CameraInfo']
        Header = typestore.types['std_msgs/msg/Header']
        Time = typestore.types['builtin_interfaces/msg/Time']
        RegionOfInterest = typestore.types['sensor_msgs/msg/RegionOfInterest']
        K = np.array([[61.5, 0.0, 31.75], [0.0, 60.25, 23.5], [0.0, 0.0, 1.0]])
        msg = CameraInfoMsg(header=Header(stamp=Time(sec=3, nanosec=5), frame_id='f'), height=48, width=64,
                            distortion_model='plumb_bob', d=np.array([0.1, 0.2, 0.3, 0.4, 0.5]), k=K.flatten(),
                            r=np.eye(3).flatten(), p=np.arange(12, dtype=np.float64), binning_x=0, binning_y=0,
                            roi=RegionOfInterest(x_offset=0, y_offset=0, height=0, width=0, do_rectify=False))
        bag_path = Path(self.tmpdir.name) / 'bag2'
        with Ros2BagWrapper._create_writer2(bag_path) as writer:
            conn = writer.add_connection('/ci', CameraInfoMsg.__msgtype__, typestore=typestore)
            writer.write(conn, 3_000_000_005, typestore.serialize_cdr(msg, CameraInfoMsg.__msgtype__))
        sentinel_model = mock.MagicMock(spec=CameraData.CameraModel)
        cam = CameraData.from_ros2_bag(bag_path, '/ci', camera_model=sentinel_model)
        self.assertIs(cam.camera_model, sentinel_model)
        np.testing.assert_array_equal(cam.P, np.arange(12, dtype=np.float64).reshape(3, 4))
        np.testing.assert_array_equal(cam.K, K)

    # ============================== visualize_FOV ==============================

    def test_visualize_FOV_shows_when_not_testing(self):
        """testing=False calls plt.show exactly once; testing=True does not."""
        cam = _make_cam()
        with mock.patch('robotdataprocess.data_types.CameraData.plt.show') as show:
            cam.visualize_FOV(depth=2.0, testing=False)
            self.assertEqual(show.call_count, 1)
            cam.visualize_FOV(depth=2.0, lidar_v_fov=(-15.0, 15.0), testing=True)
            self.assertEqual(show.call_count, 1)
        matplotlib.pyplot.close('all')

    # ============================= ROS conversion =============================

    def test_get_ros_msg_type(self):
        """ROSBAGS returns the msgtype string, RCLPY/ROSPY import CameraInfo, NONE raises."""
        self.assertEqual(CameraData.get_ros_msg_type(ROSMsgLibType.ROSBAGS), 'sensor_msgs/msg/CameraInfo')
        with mock.patch('robotdataprocess.data_types.CameraData.ModuleImporter') as importer:
            importer.get_module_attribute.return_value = 'CameraInfoCls'
            for lib in (ROSMsgLibType.RCLPY, ROSMsgLibType.ROSPY):
                self.assertEqual(CameraData.get_ros_msg_type(lib), 'CameraInfoCls')
            self.assertEqual(importer.get_module_attribute.call_args_list,
                             [mock.call('sensor_msgs.msg', 'CameraInfo')] * 2)
        with self.assertRaisesRegex(NotImplementedError, "Unsupported ROSMsgLibType"):
            CameraData.get_ros_msg_type(ROSMsgLibType.NONE)

    def _assert_common_fields(self, msg: Any, cam: CameraData) -> None:
        """Assert the non-matrix fields of a fake CameraInfo message."""
        self.assertEqual(msg.header.frame_id, 'cam')
        self.assertEqual((msg.height, msg.width), (48, 64))
        self.assertEqual(msg.distortion_model, 'plumb_bob')
        self.assertEqual((msg.binning_x, msg.binning_y), (0, 0))
        self.assertEqual((msg.roi.x_offset, msg.roi.y_offset, msg.roi.height, msg.roi.width, msg.roi.do_rectify),
                         (0, 0, 0, 0, False))

    def test_get_ros_msg_rclpy(self):
        """RCLPY uses lowercase matrix fields and rclpy Time(seconds, nanoseconds).to_msg()."""
        cam = _make_cam()
        cam.timestamps = np.array([Decimal('1.5'), Decimal('12.000345678')])
        with mock.patch('robotdataprocess.data_types.CameraData.ModuleImporter', make_fake_ros_importer([('sensor_msgs.msg', 'CameraInfo'), ('sensor_msgs.msg', 'RegionOfInterest')])):
            msg = cam.get_ros_msg(ROSMsgLibType.RCLPY, 1)
        self._assert_common_fields(msg, cam)
        self.assertEqual(msg.header.stamp, ('rclpy_stamp', 12, 345678))
        self.assertEqual(msg.d, [-0.12, 0.05, 0.001, -0.002, 0.01])
        self.assertEqual(msg.k, [61.5, 0.0, 31.75, 0.0, 60.25, 23.5, 0.0, 0.0, 1.0])
        self.assertEqual(msg.r, [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0])
        self.assertEqual(msg.p, [59.0, 0.0, 31.0, -4.5, 0.0, 58.0, 23.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        self.assertFalse(hasattr(msg, 'K'))

    def test_get_ros_msg_rospy(self):
        """ROSPY uses uppercase matrix fields and rospy.Time(secs, nsecs)."""
        cam = _make_cam()
        cam.timestamps = np.array([Decimal('7.25')])
        with mock.patch('robotdataprocess.data_types.CameraData.ModuleImporter', make_fake_ros_importer([('sensor_msgs.msg', 'CameraInfo'), ('sensor_msgs.msg', 'RegionOfInterest')])):
            msg = cam.get_ros_msg(ROSMsgLibType.ROSPY)
        self._assert_common_fields(msg, cam)
        self.assertEqual(msg.header.stamp, ('rospy_stamp', 7, 250000000))
        self.assertEqual(msg.D, [-0.12, 0.05, 0.001, -0.002, 0.01])
        self.assertEqual(msg.K, [61.5, 0.0, 31.75, 0.0, 60.25, 23.5, 0.0, 0.0, 1.0])
        self.assertEqual(msg.R, [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0])
        self.assertEqual(msg.P, [59.0, 0.0, 31.0, -4.5, 0.0, 58.0, 23.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        self.assertFalse(hasattr(msg, 'k'))

    def test_get_ros_msg_rosbags_nanoseconds(self):
        """ROSBAGS splits an asymmetric Decimal stamp into sec/nanosec exactly."""
        cam = _make_cam()
        cam.timestamps = np.array([Decimal('12.000345678')])
        msg = cam.get_ros_msg(ROSMsgLibType.ROSBAGS)
        self.assertEqual((msg.header.stamp.sec, msg.header.stamp.nanosec), (12, 345678))


    # ======================== mutation-hardening tests ========================

    def test_from_ros2_bag_reads_first_of_several_messages(self):
        """Only the first CameraInfo message is used when a topic holds several."""
        typestore = get_typestore(Stores.ROS2_HUMBLE)
        CameraInfoMsg = typestore.types['sensor_msgs/msg/CameraInfo']
        Header = typestore.types['std_msgs/msg/Header']
        Time = typestore.types['builtin_interfaces/msg/Time']
        RegionOfInterest = typestore.types['sensor_msgs/msg/RegionOfInterest']
        bag_path = Path(self.tmpdir.name) / 'bag_multi'
        with Ros2BagWrapper._create_writer2(bag_path) as writer:
            conn = writer.add_connection('/ci', CameraInfoMsg.__msgtype__, typestore=typestore)
            for k, fx in enumerate([100.0, 200.0]):
                K = np.array([[fx, 0.0, 31.75], [0.0, fx + 1.0, 23.5], [0.0, 0.0, 1.0]])
                msg = CameraInfoMsg(header=Header(stamp=Time(sec=k + 1, nanosec=0), frame_id=f'f{k}'), height=48,
                                    width=64, distortion_model='plumb_bob', d=np.zeros(5), k=K.flatten(),
                                    r=np.eye(3).flatten(), p=np.zeros(12), binning_x=0, binning_y=0,
                                    roi=RegionOfInterest(x_offset=0, y_offset=0, height=0, width=0, do_rectify=False))
                writer.write(conn, (k + 1) * 10**9, typestore.serialize_cdr(msg, CameraInfoMsg.__msgtype__))
        cam = CameraData.from_ros2_bag(bag_path, '/ci')
        self.assertEqual(cam.frame_id, 'f0')
        self.assertEqual((cam.K[0, 0], cam.K[1, 1]), (100.0, 101.0))

    def test_visualize_FOV_legend_uses_fx_and_fy(self):
        """The legend's horizontal FOV uses fx and its vertical FOV uses fy."""
        cam = _make_cam(K=[[40.0, 0.0, 32.0], [0.0, 12.0, 24.0], [0.0, 0.0, 1.0]])
        with mock.patch('robotdataprocess.data_types.CameraData.plt.show'):
            cam.visualize_FOV(depth=2.0, lidar_v_fov=(-15.0, 10.0), testing=True)
        labels: List[str] = []
        for text in matplotlib.pyplot.gcf().axes[0].get_legend().get_texts():
            labels.append(text.get_text())
        matplotlib.pyplot.close('all')

        # H = 2*atan(64/80) = 77.3 deg; V = 2*atan(48/24) = 126.9 deg
        self.assertEqual(labels, ['Camera FOV  (H=77.3°, V=126.9°)', 'LiDAR FOV  (360° H, V=[-15.0°, 10.0°])'])

    def test_align_to_imu_ts_uses_decimal_of_str(self):
        """A non binary-exact timeshift shifts by exactly Decimal(str(timeshift))."""
        images = np.zeros((2, 1, 1), dtype=np.uint8)
        image_data = ImageDataInMemory('cam', [Decimal('1.25'), Decimal('7')], 1, 1, ImageData.ImageEncoding.Mono8, images)
        cam = _make_cam(timeshift_cam_imu=0.1)
        CameraData.align_ImageData_and_CameraData_to_imu_ts([image_data], cam)
        np.testing.assert_array_equal(image_data.timestamps, np.array([Decimal('1.35'), Decimal('7.1')]))
        self.assertEqual(cam.timeshift_cam_imu, 0.0)


if __name__ == "__main__":
    unittest.main()
