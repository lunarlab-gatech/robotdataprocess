import cv2
import matplotlib
matplotlib.use('Agg')
from decimal import Decimal
import numpy as np
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from robotdataprocess.data_types.CameraData import CameraData
from robotdataprocess.data_types.Data import ROSMsgLibType
from robotdataprocess.data_types.ImageData.ImageDataInMemory import ImageDataInMemory
from robotdataprocess.data_types.ImageData.ImageData import ImageData
from robotdataprocess.ros.Ros2BagWrapper import Ros2BagWrapper
from rosbags.rosbag1 import Writer as Writer1
from rosbags.typesys import Stores, get_typestore


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestCameraData(unittest.TestCase):

    # Shared calibration values used across tests
    FX, FY = 500.0, 500.0
    CX, CY = 320.0, 240.0
    WIDTH, HEIGHT = 640, 480
    FRAME_ID = "camera_optical_frame"
    D = [0.1, -0.2, 0.0, 0.0, 0.05]

    def _make_camera(self, D=None, timeshift_cam_imu=0.0) -> CameraData:
        return CameraData.from_user_mono(
            frame_id=self.FRAME_ID,
            width=self.WIDTH,
            height=self.HEIGHT,
            fx=self.FX, fy=self.FY,
            cx=self.CX, cy=self.CY,
            timeshift_cam_imu=timeshift_cam_imu,
            D=D)

    # =========================================================================
    # ========================= DistortionModel enum ==========================
    # =========================================================================

    def test_distortion_model_to_ros_str(self):
        """ RADIAL_TANGENTIAL maps to 'plumb_bob'. """
        self.assertEqual(
            CameraData.DistortionModel.to_ros_str(CameraData.DistortionModel.RADIAL_TANGENTIAL),
            "plumb_bob")

    def test_distortion_model_from_ros_str(self):
        """ 'plumb_bob' maps back to RADIAL_TANGENTIAL. """
        self.assertEqual(
            CameraData.DistortionModel.from_ros_str("plumb_bob"),
            CameraData.DistortionModel.RADIAL_TANGENTIAL)

    def test_distortion_model_from_ros_str_unknown_raises(self):
        """ Unknown ROS distortion string raises NotImplementedError. """
        with self.assertRaises(NotImplementedError):
            CameraData.DistortionModel.from_ros_str("kannala_brandt")

    # =========================================================================
    # ============================ CameraModel enum ============================
    # =========================================================================

    def test_camera_model_from_kalibr_str(self):
        """ 'pinhole' maps to CameraModel.PINHOLE. """
        self.assertEqual(
            CameraData.CameraModel.from_kalibr_str("pinhole"),
            CameraData.CameraModel.PINHOLE)

    def test_camera_model_from_kalibr_str_unsupported_raises(self):
        """ Unknown kalibr camera model string raises NotImplementedError. """
        with self.assertRaises(NotImplementedError):
            CameraData.CameraModel.from_kalibr_str("omnidirectional")

    # =========================================================================
    # =========================== from_user_mono ==============================
    # =========================================================================

    def test_from_user_mono_K(self):
        """ K is assembled correctly from fx, fy, cx, cy. """
        cam = self._make_camera()
        expected_K = np.array([[self.FX, 0.0, self.CX],
                                [0.0, self.FY, self.CY],
                                [0.0, 0.0, 1.0]])
        np.testing.assert_array_equal(cam.K, expected_K)

    def test_from_user_mono_R_is_identity(self):
        """ R is always the identity matrix for monocular cameras. """
        cam = self._make_camera()
        np.testing.assert_array_equal(cam.R, np.eye(3))

    def test_from_user_mono_P_derived_from_K(self):
        """ P is [K | 0], i.e. K with a zero fourth column appended. """
        cam = self._make_camera()
        expected_P = np.zeros((3, 4))
        expected_P[:3, :3] = cam.K
        np.testing.assert_array_equal(cam.P, expected_P)

    def test_from_user_mono_D_default_zeros(self):
        """ Default D is five zeros when not provided. """
        cam = self._make_camera()
        np.testing.assert_array_equal(cam.D, np.zeros(5))

    def test_from_user_mono_D_custom(self):
        """ Custom D values are stored correctly. """
        cam = self._make_camera(D=self.D)
        np.testing.assert_array_equal(cam.D, np.array(self.D))

    def test_from_user_mono_metadata(self):
        """ frame_id, width, height, distortion_model, and camera_model are stored correctly. """
        cam = self._make_camera()
        self.assertEqual(cam.frame_id, self.FRAME_ID)
        self.assertEqual(cam.width, self.WIDTH)
        self.assertEqual(cam.height, self.HEIGHT)
        self.assertEqual(cam.distortion_model, CameraData.DistortionModel.RADIAL_TANGENTIAL)
        self.assertEqual(cam.camera_model, CameraData.CameraModel.PINHOLE)

    def test_from_user_mono_timeshift_cam_imu_default(self):
        """ timeshift_cam_imu defaults to 0. """
        cam = self._make_camera()
        self.assertEqual(cam.timeshift_cam_imu, 0.0)

    def test_from_user_mono_timeshift_cam_imu_custom(self):
        """ Custom timeshift_cam_imu is stored correctly. """
        cam = self._make_camera(timeshift_cam_imu=0.0456)
        self.assertEqual(cam.timeshift_cam_imu, 0.0456)

    # =========================================================================
    # ==================== from_Unreal_Engine_CameraActor =====================
    # =========================================================================

    def test_from_Unreal_Engine_CameraActor_full_width(self):
        """ 90 deg across the full 2210 px width gives f = 1105 (a 16:9 aspect applied to the height would give ~1112). """
        cam = CameraData.from_Unreal_Engine_CameraActor(self.FRAME_ID, 2210, 1251, 90.0)
        np.testing.assert_array_almost_equal(cam.K, [[1105.0, 0.0, 1105.0],
                                                     [0.0, 1105.0, 625.5],
                                                     [0.0, 0.0, 1.0]])
        self.assertEqual((cam.width, cam.height), (2210, 1251))
        self.assertEqual(cam.frame_id, self.FRAME_ID)
        np.testing.assert_array_equal(cam.D, np.zeros(5))
        np.testing.assert_array_equal(cam.R, np.eye(3))
        self.assertEqual(cam.distortion_model, CameraData.DistortionModel.RADIAL_TANGENTIAL)
        self.assertEqual(cam.camera_model, CameraData.CameraModel.PINHOLE)

    def test_from_Unreal_Engine_CameraActor_other_fov_and_size(self):
        """ A second FOV catches a hard-coded tan(45 deg); a non-square size catches swapped width/height. """
        cam = CameraData.from_Unreal_Engine_CameraActor(self.FRAME_ID, 1000, 500, 60.0)
        f = 500.0 / np.tan(np.deg2rad(30.0))
        np.testing.assert_array_almost_equal(cam.K, [[f, 0.0, 500.0], [0.0, f, 250.0], [0.0, 0.0, 1.0]])
        self.assertEqual((cam.width, cam.height), (1000, 500))

    def test_from_Unreal_Engine_CameraActor_out_of_range_raises(self):
        """ A pinhole's horizontal FOV is strictly between 0 and 180 deg. """
        for fov in [0.0, -10.0, 180.0, 200.0]:
            with self.subTest(fov=fov):
                with self.assertRaises(ValueError):
                    CameraData.from_Unreal_Engine_CameraActor(self.FRAME_ID, 1000, 500, fov)

    # =========================================================================
    # ========================= __init__ validation ===========================
    # =========================================================================

    def test_invalid_width_raises(self):
        """ Non-positive width raises ValueError. """
        with self.assertRaises(ValueError):
            CameraData(frame_id=self.FRAME_ID, width=0, height=self.HEIGHT,
                       distortion_model=CameraData.DistortionModel.RADIAL_TANGENTIAL,
                       camera_model=CameraData.CameraModel.PINHOLE,
                       timeshift_cam_imu=0.0,
                       K=np.eye(3), D=np.zeros(5), R=np.eye(3), P=np.zeros((3, 4)))

    def test_invalid_height_raises(self):
        """ Non-positive height raises ValueError. """
        with self.assertRaises(ValueError):
            CameraData(frame_id=self.FRAME_ID, width=self.WIDTH, height=-1,
                       distortion_model=CameraData.DistortionModel.RADIAL_TANGENTIAL,
                       camera_model=CameraData.CameraModel.PINHOLE,
                       timeshift_cam_imu=0.0,
                       K=np.eye(3), D=np.zeros(5), R=np.eye(3), P=np.zeros((3, 4)))

    def test_K_wrong_shape_raises(self):
        """ K with wrong shape raises an error. """
        with self.assertRaises(Exception):
            CameraData(frame_id=self.FRAME_ID, width=self.WIDTH, height=self.HEIGHT,
                       distortion_model=CameraData.DistortionModel.RADIAL_TANGENTIAL,
                       camera_model=CameraData.CameraModel.PINHOLE,
                       timeshift_cam_imu=0.0,
                       K=np.eye(4), D=np.zeros(5), R=np.eye(3), P=np.zeros((3, 4)))

    def test_P_wrong_shape_raises(self):
        """ P with wrong shape raises an error. """
        with self.assertRaises(Exception):
            CameraData(frame_id=self.FRAME_ID, width=self.WIDTH, height=self.HEIGHT,
                       distortion_model=CameraData.DistortionModel.RADIAL_TANGENTIAL,
                       camera_model=CameraData.CameraModel.PINHOLE,
                       timeshift_cam_imu=0.0,
                       K=np.eye(3), D=np.zeros(5), R=np.eye(3), P=np.zeros((3, 3)))

    # =========================================================================
    # ============================ get_ros_msg ================================
    # =========================================================================

    def test_get_ros_msg_rosbags_fields(self):
        """ ROSBAGS message has correct header, dims, distortion model, and matrices. """
        cam = self._make_camera(D=self.D)
        msg = cam.get_ros_msg(ROSMsgLibType.ROSBAGS, 0)

        self.assertEqual(msg.header.frame_id, self.FRAME_ID)
        self.assertEqual(msg.header.stamp.sec, 0)
        self.assertEqual(msg.header.stamp.nanosec, 0)
        self.assertEqual(msg.width, self.WIDTH)
        self.assertEqual(msg.height, self.HEIGHT)
        self.assertEqual(msg.distortion_model, "plumb_bob")
        np.testing.assert_array_almost_equal(msg.d, np.array(self.D))
        np.testing.assert_array_almost_equal(msg.k, cam.K.flatten())
        np.testing.assert_array_almost_equal(msg.r, cam.R.flatten())
        np.testing.assert_array_almost_equal(msg.p, cam.P.flatten())

    def test_get_ros_msg_rosbags_binning_and_roi(self):
        """ ROSBAGS message has binning and ROI zeroed out. """
        cam = self._make_camera()
        msg = cam.get_ros_msg(ROSMsgLibType.ROSBAGS, 0)

        self.assertEqual(msg.binning_x, 0)
        self.assertEqual(msg.binning_y, 0)
        self.assertEqual(msg.roi.x_offset, 0)
        self.assertEqual(msg.roi.y_offset, 0)
        self.assertEqual(msg.roi.width, 0)
        self.assertEqual(msg.roi.height, 0)
        self.assertFalse(msg.roi.do_rectify)

    def test_get_ros_msg_none_raises(self):
        """ NONE lib type raises NotImplementedError. """
        cam = self._make_camera()
        with self.assertRaises(NotImplementedError):
            cam.get_ros_msg(ROSMsgLibType.NONE, 0)

    # =========================================================================
    # ========================= Manipulation Methods ==========================
    # =========================================================================

    # =========================================================================
    # =========================== from_kalibr_mono ============================
    # =========================================================================

    KALIBR_YAML = Path(Path('.'), 'tests', 'files', 'test_CameraData', 'test_from_kalibr_mon', 'stereo.yaml').absolute()

    def test_from_kalibr_mono_cam0_intrinsics(self):
        """ cam0 K matrix is assembled correctly from kalibr intrinsics. """
        cam = CameraData.from_kalibr_mono(self.KALIBR_YAML, 'cam0')
        expected_K = np.array([[940.862825677534,  0.0,               799.1626975233576],
                                [0.0,               938.554923506332,  559.295406893583 ],
                                [0.0,               0.0,               1.0              ]])
        np.testing.assert_array_almost_equal(cam.K, expected_K)

    def test_from_kalibr_mono_cam0_distortion(self):
        """ cam0 D vector matches kalibr distortion_coeffs. """
        cam = CameraData.from_kalibr_mono(self.KALIBR_YAML, 'cam0')
        expected_D = np.array([-0.1008504099655989, 0.08905706623788286,
                                0.0007516966627205781, -0.0011958374307601393])
        np.testing.assert_array_almost_equal(cam.D, expected_D)

    def test_from_kalibr_mono_cam0_resolution(self):
        """ cam0 width and height match kalibr resolution. """
        cam = CameraData.from_kalibr_mono(self.KALIBR_YAML, 'cam0')
        self.assertEqual(cam.width, 1600)
        self.assertEqual(cam.height, 1100)

    def test_from_kalibr_mono_cam0_R_and_P(self):
        """ R is identity and P's intrinsic part is the precomputed undistorted target K. """
        cam = CameraData.from_kalibr_mono(self.KALIBR_YAML, 'cam0')
        np.testing.assert_array_equal(cam.R, np.eye(3))
        expected_new_K = CameraData._compute_undistorted_K_mono(
            cam.K, cam.D, np.eye(3), (cam.width, cam.height), cam.distortion_model, 0.0)
        expected_P = np.zeros((3, 4))
        expected_P[:3, :3] = expected_new_K
        np.testing.assert_array_almost_equal(cam.P, expected_P)

    def test_from_kalibr_mono_cam0_frame_id_and_model(self):
        """ frame_id is the camera name and distortion/camera models are correct. """
        cam = CameraData.from_kalibr_mono(self.KALIBR_YAML, 'cam0')
        self.assertEqual(cam.frame_id, 'cam0')
        self.assertEqual(cam.distortion_model, CameraData.DistortionModel.RADIAL_TANGENTIAL)
        self.assertEqual(cam.camera_model, CameraData.CameraModel.PINHOLE)

    def test_from_kalibr_mono_cam1_intrinsics(self):
        """ cam1 K matrix is assembled correctly from kalibr intrinsics. """
        cam = CameraData.from_kalibr_mono(self.KALIBR_YAML, 'cam1')
        expected_K = np.array([[934.5190744321391,  0.0,               792.8073165035943],
                                [0.0,               932.525429508503,  562.7061769000949],
                                [0.0,               0.0,               1.0             ]])
        np.testing.assert_array_almost_equal(cam.K, expected_K)

    def test_from_kalibr_mono_cam0_timeshift_cam_imu_defaults_to_zero(self):
        """ cam0 has no timeshift_cam_imu key, so it defaults to 0. """
        cam = CameraData.from_kalibr_mono(self.KALIBR_YAML, 'cam0')
        self.assertEqual(cam.timeshift_cam_imu, 0.0)

    def test_from_kalibr_mono_cam1_timeshift_cam_imu_loaded(self):
        """ cam1 timeshift_cam_imu is loaded from the YAML key. """
        cam = CameraData.from_kalibr_mono(self.KALIBR_YAML, 'cam1')
        self.assertEqual(cam.timeshift_cam_imu, 0.0123)

    def test_from_kalibr_mono_missing_camera_raises(self):
        """ Requesting a camera not in the YAML raises KeyError. """
        with self.assertRaises(KeyError):
            CameraData.from_kalibr_mono(self.KALIBR_YAML, 'cam99')

    def test_from_kalibr_str_unsupported_raises(self):
        """ from_kalibr_str raises NotImplementedError for unknown models. """
        with self.assertRaises(NotImplementedError):
            CameraData.DistortionModel.from_kalibr_str('kannala_brandt')

    # =========================================================================
    # ============================ visualize_FOV ==============================
    # =========================================================================

    def test_visualize_FOV_camera_only(self):
        """ visualize_FOV with no LiDAR overlay does not crash. """
        cam = self._make_camera()
        cam.visualize_FOV(depth=5.0, testing=True)

    def test_visualize_FOV_with_lidar(self):
        """ visualize_FOV with a LiDAR vertical FOV overlay does not crash. """
        cam = self._make_camera()
        cam.visualize_FOV(depth=5.0, lidar_v_fov=(-15.0, 15.0), testing=True)

    # =========================================================================
    # ========================= Manipulation Methods ==========================
    # =========================================================================

    def test_sync_to_ImageData(self):
        """ sync_to_ImageData copies timestamps from ImageDataInMemory exactly. """
        timestamps = [Decimal('1.0'), Decimal('2.0'), Decimal('3.0')]
        images = np.zeros((3, self.HEIGHT, self.WIDTH), dtype=np.uint8)
        image_data = ImageDataInMemory(
            frame_id=self.FRAME_ID,
            timestamps=timestamps,
            height=self.HEIGHT,
            width=self.WIDTH,
            encoding=ImageData.ImageEncoding.Mono8,
            images=images)

        cam = self._make_camera()
        cam.sync_to_ImageData(image_data)

        np.testing.assert_array_equal(cam.timestamps, np.array(timestamps))


    # =========================================================================
    # ============================ from_ros1_bag ==============================
    # =========================================================================

    def _write_ros1_camera_info_bag(self, bag_path: Path, topic: str, frame_id: str,
                                    width: int, height: int, distortion_model: str,
                                    K: np.ndarray, D: np.ndarray,
                                    R: np.ndarray, P: np.ndarray,
                                    write_message: bool = True) -> None:
        """
        Write a ROS1 bag with a sensor_msgs/CameraInfo topic holding a single message, or no messages if
        ``write_message`` is False.
        """
        typestore = get_typestore(Stores.ROS1_NOETIC)
        CameraInfoMsg = typestore.types['sensor_msgs/msg/CameraInfo']
        Header = typestore.types['std_msgs/msg/Header']
        Time = typestore.types['builtin_interfaces/msg/Time']
        RegionOfInterest = typestore.types['sensor_msgs/msg/RegionOfInterest']

        msg = CameraInfoMsg(
            header=Header(seq=0, stamp=Time(sec=1, nanosec=0), frame_id=frame_id),
            height=height,
            width=width,
            distortion_model=distortion_model,
            D=D,
            K=K.flatten(),
            R=R.flatten(),
            P=P.flatten(),
            binning_x=0,
            binning_y=0,
            roi=RegionOfInterest(x_offset=0, y_offset=0, height=0, width=0, do_rectify=False),
        )

        with Writer1(bag_path) as writer:
            conn = writer.add_connection(topic, CameraInfoMsg.__msgtype__, typestore=typestore)
            if write_message:
                writer.write(conn, 1_000_000_000, typestore.serialize_ros1(msg, CameraInfoMsg.__msgtype__))

    def test_from_ros1_bag(self):
        """Write a ROS1 bag with a CameraInfo message and verify from_ros1_bag round-trips."""
        topic = '/camera/camera_info'
        frame_id = 'camera_optical_frame'
        width, height = 640, 480
        distortion_model_str = 'plumb_bob'
        D = np.array([0.1, -0.2, 0.003, -0.0015, 0.05])
        K = np.array([[940.86, 0.0,    799.16],
                      [0.0,    938.55, 559.29],
                      [0.0,    0.0,    1.0   ]])
        R = np.array([[ 0.99998,  0.00412, -0.00431],
                      [-0.00413,  0.99999, -0.00180],
                      [ 0.00430,  0.00182,  0.99999]])
        P = np.array([[920.14,   0.0,    801.33,  -55.208],
                      [  0.0,   935.71,  561.05,    0.0  ],
                      [  0.0,     0.0,     1.0,     0.0  ]])

        with tempfile.TemporaryDirectory() as tmpdir:
            bag_path = Path(tmpdir) / 'camera_info.bag'
            self._write_ros1_camera_info_bag(bag_path, topic, frame_id, width, height,
                                             distortion_model_str, K, D, R, P)

            cam = CameraData.from_ros1_bag(bag_path, topic)

            self.assertEqual(cam.frame_id, frame_id)
            self.assertEqual(cam.width, width)
            self.assertEqual(cam.height, height)
            self.assertEqual(cam.distortion_model, CameraData.DistortionModel.RADIAL_TANGENTIAL)
            self.assertEqual(cam.camera_model, CameraData.CameraModel.PINHOLE)
            self.assertEqual(cam.timeshift_cam_imu, 0.0)
            np.testing.assert_array_almost_equal(cam.K, K)
            np.testing.assert_array_almost_equal(cam.D, D)
            np.testing.assert_array_almost_equal(cam.R, R)
            np.testing.assert_array_almost_equal(cam.P, P)

            cam_shifted = CameraData.from_ros1_bag(bag_path, topic, timeshift_cam_imu=0.0789)
            self.assertEqual(cam_shifted.timeshift_cam_imu, 0.0789)

            with self.assertRaises(ValueError):
                CameraData.from_ros1_bag(bag_path, '/nonexistent_topic')

    def test_from_ros1_bag_no_messages_raises(self):
        """ A CameraInfo topic with no messages raises ValueError. """
        with tempfile.TemporaryDirectory() as tmpdir:
            bag_path = Path(tmpdir) / 'camera_info_empty.bag'
            self._write_ros1_camera_info_bag(bag_path, '/camera_info', 'cam', 640, 480, 'plumb_bob',
                                             np.eye(3), np.zeros(5), np.eye(3), np.zeros((3, 4)),
                                             write_message=False)
            with self.assertRaises(ValueError):
                CameraData.from_ros1_bag(bag_path, '/camera_info')

    def test_from_ros1_bag_unsupported_distortion_model_raises(self):
        """ A distortion model other than plumb_bob raises NotImplementedError. """
        with tempfile.TemporaryDirectory() as tmpdir:
            bag_path = Path(tmpdir) / 'camera_info_equidistant.bag'
            self._write_ros1_camera_info_bag(bag_path, '/camera_info', 'cam', 640, 480, 'equidistant',
                                             np.eye(3), np.zeros(4), np.eye(3), np.zeros((3, 4)))
            with self.assertRaises(NotImplementedError):
                CameraData.from_ros1_bag(bag_path, '/camera_info')

    # =========================================================================
    # ============================ from_ros2_bag ==============================
    # =========================================================================

    def _write_ros2_camera_info_bag(self, bag_path: Path, topic: str, frame_id: str,
                                    width: int, height: int, distortion_model: str,
                                    K: np.ndarray, D: np.ndarray, R: np.ndarray, P: np.ndarray,
                                    write_message: bool = True) -> None:
        """
        Write a ROS2 bag with a sensor_msgs/msg/CameraInfo topic holding a single message, or no messages if
        ``write_message`` is False.
        """
        typestore = get_typestore(Stores.ROS2_HUMBLE)
        CameraInfoMsg = typestore.types['sensor_msgs/msg/CameraInfo']
        Header = typestore.types['std_msgs/msg/Header']
        Time = typestore.types['builtin_interfaces/msg/Time']
        RegionOfInterest = typestore.types['sensor_msgs/msg/RegionOfInterest']

        msg = CameraInfoMsg(
            header=Header(stamp=Time(sec=1, nanosec=0), frame_id=frame_id),
            height=height,
            width=width,
            distortion_model=distortion_model,
            d=D,
            k=K.flatten(),
            r=R.flatten(),
            p=P.flatten(),
            binning_x=0,
            binning_y=0,
            roi=RegionOfInterest(x_offset=0, y_offset=0, height=0, width=0, do_rectify=False),
        )

        with Ros2BagWrapper._create_writer2(bag_path) as writer:
            conn = writer.add_connection(topic, CameraInfoMsg.__msgtype__, typestore=typestore)
            if write_message:
                writer.write(conn, 1_000_000_000, typestore.serialize_cdr(msg, CameraInfoMsg.__msgtype__))

    def test_from_ros2_bag(self):
        """Write a ROS2 bag with a CameraInfo message and verify from_ros2_bag round-trips."""
        topic = '/Go2/camera_info'
        frame_id = 'go2_camera_optical'
        width, height = 848, 480
        D = np.array([0.012, -0.034, 0.0005, -0.0007, 0.0021])
        K = np.array([[417.97, 0.0,    421.43],
                      [0.0,    417.52, 241.87],
                      [0.0,    0.0,    1.0   ]])
        R = np.array([[ 0.99997,  0.00512, -0.00561],
                      [-0.00511,  0.99998,  0.00230],
                      [ 0.00562, -0.00227,  0.99998]])
        P = np.array([[410.25,   0.0,    423.10,  -20.513],
                      [  0.0,   410.25,  240.66,    0.0  ],
                      [  0.0,     0.0,     1.0,     0.0  ]])

        with tempfile.TemporaryDirectory() as tmpdir:
            bag_path = Path(tmpdir) / 'camera_info_ros2'
            self._write_ros2_camera_info_bag(bag_path, topic, frame_id, width, height, 'plumb_bob', K, D, R, P)

            cam = CameraData.from_ros2_bag(bag_path, topic)

            self.assertEqual(cam.frame_id, frame_id)
            self.assertEqual(cam.width, width)
            self.assertEqual(cam.height, height)
            self.assertEqual(cam.distortion_model, CameraData.DistortionModel.RADIAL_TANGENTIAL)
            self.assertEqual(cam.camera_model, CameraData.CameraModel.PINHOLE)
            self.assertEqual(cam.timeshift_cam_imu, 0.0)
            np.testing.assert_array_equal(cam.K, K)
            np.testing.assert_array_equal(cam.D, D)
            np.testing.assert_array_equal(cam.R, R)
            np.testing.assert_array_equal(cam.P, P)

            cam_shifted = CameraData.from_ros2_bag(bag_path, topic, timeshift_cam_imu=0.0789)
            self.assertEqual(cam_shifted.timeshift_cam_imu, 0.0789)

            with self.assertRaises(ValueError):
                CameraData.from_ros2_bag(bag_path, '/nonexistent_topic')

    def test_from_ros2_bag_no_messages_raises(self):
        """ A CameraInfo topic with no messages raises ValueError. """
        with tempfile.TemporaryDirectory() as tmpdir:
            bag_path = Path(tmpdir) / 'camera_info_ros2_empty'
            self._write_ros2_camera_info_bag(bag_path, '/camera_info', 'cam', 640, 480, 'plumb_bob',
                                             np.eye(3), np.zeros(5), np.eye(3), np.zeros((3, 4)),
                                             write_message=False)
            with self.assertRaises(ValueError):
                CameraData.from_ros2_bag(bag_path, '/camera_info')

    def test_from_ros2_bag_unsupported_distortion_model_raises(self):
        """ A distortion model other than plumb_bob raises NotImplementedError, as in from_ros1_bag. """
        with tempfile.TemporaryDirectory() as tmpdir:
            bag_path = Path(tmpdir) / 'camera_info_ros2_equidistant'
            self._write_ros2_camera_info_bag(bag_path, '/camera_info', 'cam', 640, 480, 'equidistant',
                                             np.eye(3), np.zeros(4), np.eye(3), np.zeros((3, 4)))
            with self.assertRaises(NotImplementedError):
                CameraData.from_ros2_bag(bag_path, '/camera_info')

    # =========================================================================
    # ========================= Multi Data Methods =============================
    # =========================================================================

    def test_align_ImageData_and_CameraData_to_imu_ts(self):
        """ ImageData timestamps are shifted by timeshift_cam_imu, and it is then reset to 0. """
        timestamps_1 = [Decimal('1.0'), Decimal('2.0'), Decimal('3.0')]
        images_1 = np.zeros((3, self.HEIGHT, self.WIDTH), dtype=np.uint8)
        image_data_1 = ImageDataInMemory(
            frame_id=self.FRAME_ID,
            timestamps=timestamps_1,
            height=self.HEIGHT,
            width=self.WIDTH,
            encoding=ImageData.ImageEncoding.Mono8,
            images=images_1)

        timestamps_2 = [Decimal('4.0'), Decimal('5.0')]
        images_2 = np.zeros((2, self.HEIGHT, self.WIDTH), dtype=np.uint8)
        image_data_2 = ImageDataInMemory(
            frame_id=self.FRAME_ID,
            timestamps=timestamps_2,
            height=self.HEIGHT,
            width=self.WIDTH,
            encoding=ImageData.ImageEncoding.Mono8,
            images=images_2)

        cam = self._make_camera(timeshift_cam_imu=0.5)

        CameraData.align_ImageData_and_CameraData_to_imu_ts([image_data_1, image_data_2], cam)

        expected_timestamps_1 = np.array([Decimal('1.5'), Decimal('2.5'), Decimal('3.5')])
        expected_timestamps_2 = np.array([Decimal('4.5'), Decimal('5.5')])
        np.testing.assert_array_equal(image_data_1.timestamps, expected_timestamps_1)
        np.testing.assert_array_equal(image_data_2.timestamps, expected_timestamps_2)
        self.assertEqual(cam.timeshift_cam_imu, 0.0)

    def test_crop_to_matched_raises(self):
        """ crop_to_matched raises NotImplementedError. """
        cam1 = self._make_camera()
        cam2 = self._make_camera()
        with self.assertRaises(NotImplementedError):
            CameraData.crop_to_matched(cam1, cam2, Decimal("0.01"))

    def test_eq(self):
        """ Test __eq__ compares width/height, models, timeshift, and K/D/R/P, not just frame_id. """
        cam = self._make_camera(D=self.D, timeshift_cam_imu=0.1)

        # Identical values should be equal
        cam_same = self._make_camera(D=self.D, timeshift_cam_imu=0.1)
        self.assertEqual(cam, cam_same)

        # Different distortion coefficients (and thus D) should not be equal
        cam_diff_D = self._make_camera(D=[0.2, -0.1, 0.0, 0.0, 0.0], timeshift_cam_imu=0.1)
        self.assertNotEqual(cam, cam_diff_D)

        # Different timeshift_cam_imu should not be equal
        cam_diff_timeshift = self._make_camera(D=self.D, timeshift_cam_imu=0.2)
        self.assertNotEqual(cam, cam_diff_timeshift)

        # Different width/height should not be equal
        cam_diff_size = CameraData.from_user_mono(
            frame_id=self.FRAME_ID, width=self.WIDTH + 1, height=self.HEIGHT,
            fx=self.FX, fy=self.FY, cx=self.CX, cy=self.CY, timeshift_cam_imu=0.1, D=self.D)
        self.assertNotEqual(cam, cam_diff_size)

        # Different K (via different fx) should not be equal
        cam_diff_K = CameraData.from_user_mono(
            frame_id=self.FRAME_ID, width=self.WIDTH, height=self.HEIGHT,
            fx=self.FX + 10, fy=self.FY, cx=self.CX, cy=self.CY, timeshift_cam_imu=0.1, D=self.D)
        self.assertNotEqual(cam, cam_diff_K)



@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestCameraDataIntrinsicsAccess(unittest.TestCase):
    """ fx/fy/cx/cy read K; from_user_mono's K is bitwise the K robotdatapy built from a flat 9-list. """

    def test_fx_fy_cx_cy(self):
        """ Each property is the matching K entry as np.float64, and follows K. """
        cam = CameraData.from_user_mono('cam', 640, 480, 525.5, 524.25, 319.75, 241.5)
        self.assertEqual((cam.fx, cam.fy, cam.cx, cam.cy), (525.5, 524.25, 319.75, 241.5))
        for value in (cam.fx, cam.fy, cam.cx, cam.cy):
            self.assertIs(type(value), np.float64)
        cam.K[0, 2] = 100.0
        self.assertEqual(cam.cx, 100.0)
        with self.assertRaises(AttributeError):
            cam.fx = 1.0

    def test_from_user_mono_K_matches_flat_list_K(self):
        """ np.array(K9).reshape((3, 3)) of a zero-skew float list equals from_user_mono's K byte for byte. """
        k_flat = [525.5, 0.0, 319.75, 0.0, 524.25, 241.5, 0.0, 0.0, 1.0]
        list_K = np.array(k_flat).reshape((3, 3))
        for D in (None, [0.0, 0.0, 0.0, 0.0], np.zeros(5), np.zeros(8), [], [-0.28, 0.07, 0.0002, 0.00002, 0.0]):
            with self.subTest(D=D):
                cam = CameraData.from_user_mono('cam', 640, 480, k_flat[0], k_flat[4], k_flat[2], k_flat[5], D=D)
                self.assertEqual(cam.K.tobytes(), list_K.tobytes())
                self.assertEqual(cam.K.dtype, list_K.dtype)

    def test_from_user_mono_rejects_unsupported_distortion_lengths(self):
        """ cv2 rejects 1-3 distortion coefficients, so such cameras cannot be built. """
        with self.assertRaises(cv2.error):
            CameraData.from_user_mono('cam', 640, 480, 525.5, 524.25, 319.75, 241.5, D=[0.0, 0.0, 0.0])


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestCameraDataFromKMono(unittest.TestCase):
    """ from_K_mono builds the CameraData of K's focal lengths and principal point, D and size. """

    def test_flat_and_square_K(self) -> None:
        K_3x3: np.ndarray = np.array([[400.0, 0.0, 320.0], [0.0, 410.0, 240.0], [0.0, 0.0, 1.0]])
        for name, K in (('flat list', K_3x3.flatten().tolist()), ('3x3 array', K_3x3)):
            with self.subTest(K=name):
                camera = CameraData.from_K_mono('camera', 640, 480, K, [0.1, 0.2, 0.0, 0.0])
                np.testing.assert_array_equal(camera.K, K_3x3)
                self.assertEqual(camera.K.shape, (3, 3))
                np.testing.assert_array_equal(camera.D, np.array([0.1, 0.2, 0.0, 0.0]))
                self.assertEqual((camera.width, camera.height), (640, 480))

    def test_integer_model_becomes_float_with_equal_values(self) -> None:
        # Hercules' class constants are ints; numpy ints for the size are what camera_info readers can give
        camera: CameraData = CameraData.from_K_mono('camera', np.int64(752), np.int64(480),
                                                    [376, 0, 375, 0, 377, 240, 0, 0, 1], [0, 0, 0, 0])
        self.assertIsInstance(camera, CameraData)
        np.testing.assert_array_equal(camera.K, [[376.0, 0.0, 375.0], [0.0, 377.0, 240.0], [0.0, 0.0, 1.0]])
        self.assertEqual(camera.K.dtype, np.float64)
        self.assertEqual((camera.fx, camera.fy, camera.cx, camera.cy), (376.0, 377.0, 375.0, 240.0))
        np.testing.assert_array_equal(camera.D, np.zeros(4))
        self.assertEqual(camera.D.dtype, np.float64)
        self.assertEqual((camera.width, camera.height), (752, 480))
        self.assertIs(type(camera.width), int)
        self.assertIs(type(camera.height), int)

    def test_empty_distortion(self) -> None:
        camera: CameraData = CameraData.from_K_mono('camera', 640, 480,
                                                    [400.0, 0.0, 320.0, 0.0, 410.0, 240.0, 0.0, 0.0, 1.0], [])
        self.assertEqual(camera.D.shape, (0,))

    def test_skew_or_projective_last_row_raises(self) -> None:
        # CameraData keeps only fx, fy, cx and cy, so any other non-zero entry would be silently dropped
        for index in (1, 3, 6, 7):
            with self.subTest(index=index):
                K: list = [400.0, 0.0, 320.0, 0.0, 410.0, 240.0, 0.0, 0.0, 1.0]
                K[index] = 0.5
                with self.assertRaisesRegex(ValueError, "zero skew and a last row of"):
                    CameraData.from_K_mono('camera', 640, 480, K, [0.0] * 4)
        K = [400.0, 0.0, 320.0, 0.0, 410.0, 240.0, 0.0, 0.0, 2.0]
        with self.assertRaisesRegex(ValueError, "zero skew and a last row of"):
            CameraData.from_K_mono('camera', 640, 480, K, [0.0] * 4)

    def test_equals_from_user_mono(self) -> None:
        """ Every field (frame_id, R, P, models, timeshift) is from_user_mono's for K's entries and D. """
        D: np.ndarray = np.array([-0.05777877, 0.07112837, 0.00023892, 0.00063587, -0.02272155])
        camera: CameraData = CameraData.from_K_mono('cam_left', 640, 480,
                                                    np.array([[605.5, 0.0, 324.25], [0.0, 604.75, 246.5],
                                                              [0.0, 0.0, 1.0]]), D)
        expected: CameraData = CameraData.from_user_mono('cam_left', 640, 480, 605.5, 604.75, 324.25, 246.5, D=D)
        self.assertEqual(camera.frame_id, 'cam_left')
        self.assertEqual(camera, expected)
        for name in ('K', 'D', 'R', 'P'):
            with self.subTest(field=name):
                self.assertEqual(getattr(camera, name).tobytes(), getattr(expected, name).tobytes())

    def test_K_of_wrong_size_raises(self) -> None:
        with self.assertRaises(ValueError):
            CameraData.from_K_mono('camera', 640, 480, [400.0, 0.0, 320.0, 0.0, 410.0, 240.0, 0.0, 0.0], [])


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestCameraDataFromCameraInfoMsg(unittest.TestCase):

    # Every entry distinct, so a K/P mix-up, a transposed reshape or a swapped width/height shows
    K = np.array([[940.86, 0.0, 799.16], [0.0, 938.55, 559.29], [0.0, 0.0, 1.0]])
    D = np.array([0.1, -0.2, 0.003, -0.0015, 0.05])
    R = np.array([[0.99998, 0.00412, -0.00431], [-0.00413, 0.99999, -0.00180], [0.00430, 0.00182, 0.99999]])
    P = np.array([[920.14, 0.0, 801.33, -55.208], [0.0, 935.71, 561.05, 0.0], [0.0, 0.0, 1.0, 0.0]])

    def _msg(self, store: Stores, distortion_model: str = 'plumb_bob'):
        """ A CameraInfo as a bag of that ROS version deserializes it: lowercase matrix fields in ROS2, uppercase in ROS1. """
        types = get_typestore(store).types
        upper: bool = store == Stores.ROS1_NOETIC
        header_args: dict = dict(stamp=types['builtin_interfaces/msg/Time'](sec=1, nanosec=0), frame_id='cam_optical')
        if upper:
            header_args['seq'] = 0
        matrices: dict = {('K' if upper else 'k'): self.K.flatten(), ('D' if upper else 'd'): self.D,
                          ('R' if upper else 'r'): self.R.flatten(), ('P' if upper else 'p'): self.P.flatten()}
        return types['sensor_msgs/msg/CameraInfo'](
            header=types['std_msgs/msg/Header'](**header_args), height=480, width=640,
            distortion_model=distortion_model, binning_x=0, binning_y=0,
            roi=types['sensor_msgs/msg/RegionOfInterest'](x_offset=0, y_offset=0, height=0, width=0, do_rectify=False),
            **matrices)

    def _assert_calibration(self, cam: CameraData) -> None:
        """ Every field of the message, in its place and shape. """
        self.assertEqual((cam.frame_id, cam.width, cam.height), ('cam_optical', 640, 480))
        self.assertEqual(cam.distortion_model, CameraData.DistortionModel.RADIAL_TANGENTIAL)
        self.assertEqual((cam.K.shape, cam.D.shape, cam.R.shape, cam.P.shape), ((3, 3), (5,), (3, 3), (3, 4)))
        np.testing.assert_array_equal(cam.K, self.K)
        np.testing.assert_array_equal(cam.D, self.D)
        np.testing.assert_array_equal(cam.R, self.R)
        np.testing.assert_array_equal(cam.P, self.P)

    def test_ros2_message_with_defaults(self):
        """ A ROS2 message needs no field names; the model defaults to pinhole and the time shift to 0. """
        cam = CameraData.from_camera_info_msg(self._msg(Stores.ROS2_HUMBLE))
        self._assert_calibration(cam)
        self.assertEqual((cam.camera_model, cam.timeshift_cam_imu), (CameraData.CameraModel.PINHOLE, 0.0))

    def test_ros1_message_with_explicit_arguments(self):
        """ ROS1's uppercase field names, and a given camera model and time shift, are passed through. """
        sentinel_model = mock.MagicMock(spec=CameraData.CameraModel)
        cam = CameraData.from_camera_info_msg(self._msg(Stores.ROS1_NOETIC), sentinel_model, 0.0789, ('K', 'D', 'R', 'P'))
        self._assert_calibration(cam)
        self.assertIs(cam.camera_model, sentinel_model)
        self.assertEqual(cam.timeshift_cam_imu, 0.0789)

    def test_unsupported_distortion_model_raises(self):
        """ Only plumb_bob is read from ROS. """
        with self.assertRaises(NotImplementedError):
            CameraData.from_camera_info_msg(self._msg(Stores.ROS2_HUMBLE, 'equidistant'))


if __name__ == "__main__":
    unittest.main()
