from decimal import Decimal
import json
import numpy as np
import os
from pathlib import Path
from robotdataprocess.data_types.Data import CoordinateFrame, ROSMsgLibType, TransformType
from robotdataprocess.data_types.TransformationData import TransformationData
from scipy.spatial.transform import Rotation as R
import tempfile
from test_OdometryData_lock import fake_rospy_modules, FakeRospyTime
from typing import List
import unittest
import unittest.mock


def make_lock_transform(frame: CoordinateFrame = CoordinateFrame.NED) -> TransformationData:
    """ Builds a transform with asymmetric translation/orientation and a fractional timestamp. """
    tf = TransformationData('parent', 'child', np.array([1.0, 2.0, 3.0]),
                            np.array([0.1, -0.2, 0.3, 0.9273618495495703]), frame)
    tf.timestamps = np.array([Decimal('5.250000001')], dtype=object)
    return tf


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestTransformationDataLock(unittest.TestCase):
    """ Locks TransformationData loaders, frame conversions, visualization and ROS conversions. """

    def test_round_timestamps_uses_cache_hook(self):
        """ round_timestamps quantizes the single zero timestamp and calls the no-op cache hook. """
        tf = TransformationData.from_matrix('a', 'b', np.eye(4), CoordinateFrame.FLU)
        tf.round_timestamps(2)
        self.assertEqual(str(tf.timestamps[0]), '0.00')

    # ============================ Loaders ============================

    def test_from_HERCULES_settings_json_sensor_block_and_errors(self):
        """ 'Sensor' reads the Sensors block (case-insensitive); missing robot/sensor and bad type raise. """
        settings: dict = {"Vehicles": {"robot1": {
            "Cameras": {"cam": {"X": 9, "Y": 9, "Z": 9, "Roll": 0, "Pitch": 0, "Yaw": 0}},
            "Sensors": {"lidar": {"X": 1.5, "Y": -2, "Z": 0.25, "Roll": 0, "Pitch": 0, "Yaw": 90},
                        "imu": {"X": 0, "Y": 0, "Z": 0, "Roll": 10, "Pitch": 20, "Yaw": 30}}}}}
        with tempfile.TemporaryDirectory() as tmp_dir:
            json_path = str(Path(tmp_dir) / 'settings.json')
            with open(json_path, 'w') as f:
                json.dump(settings, f)

            tf = TransformationData.from_HERCULES_settings_json(json_path, 'robot1', 'SENSOR', 'lidar')
            self.assertEqual((tf.frame_id, tf.child_frame_id, tf.frame), ('robot1', 'lidar', CoordinateFrame.NED))
            np.testing.assert_array_equal(tf.translation, [1.5, -2.0, 0.25])
            np.testing.assert_array_equal(tf.orientation, R.from_euler('xyz', [0, 0, 90], degrees=True).as_quat())
            np.testing.assert_allclose(tf.orientation, [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)], atol=1e-15)

            # Roll/pitch/yaw are extrinsic x-y-z Euler angles (lowercase 'xyz'), not intrinsic 'XYZ'
            tf_imu = TransformationData.from_HERCULES_settings_json(json_path, 'robot1', 'Sensor', 'imu')
            np.testing.assert_array_equal(tf_imu.orientation,
                                          R.from_euler('xyz', [10, 20, 30], degrees=True).as_quat())
            self.assertFalse(np.allclose(tf_imu.orientation,
                                         R.from_euler('XYZ', [10, 20, 30], degrees=True).as_quat()))

            with self.assertRaisesRegex(KeyError, "Robot 'robot2' not found in Vehicles"):
                TransformationData.from_HERCULES_settings_json(json_path, 'robot2', 'Sensor', 'lidar')
            with self.assertRaisesRegex(ValueError, "sensor_type must be 'Camera' or 'Sensor'"):
                TransformationData.from_HERCULES_settings_json(json_path, 'robot1', 'Imu', 'lidar')
            with self.assertRaisesRegex(KeyError, "Sensor 'cam' not found on robot 'robot1'"):
                TransformationData.from_HERCULES_settings_json(json_path, 'robot1', 'Sensor', 'cam')

    def test_from_kalibr_frame_names_and_non_4x4(self):
        """ from_kalibr maps only 'cam'/'cn' to the camera name and rejects non-4x4 matrices. """
        matrix: List[List[float]] = [[0, -1, 0, 0.5], [1, 0, 0, -0.25], [0, 0, 1, 2], [0, 0, 0, 1]]
        yaml_text: str = (f"cam1:\n  T_imu_cam: {matrix}\n  T_cn_imu: {matrix}\n  T_cam_imu_body: {matrix}\n"
                          f"  T_cam_bad: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]\n")
        with tempfile.TemporaryDirectory() as tmp_dir:
            yaml_path = Path(tmp_dir) / 'kalibr.yaml'
            yaml_path.write_text(yaml_text)

            tf = TransformationData.from_kalibr(yaml_path, 'cam1', 'T_imu_cam', CoordinateFrame.FLU)
            self.assertEqual((tf.frame_id, tf.child_frame_id), ('imu', 'cam'))
            np.testing.assert_array_equal(tf.translation, [0.5, -0.25, 2.0])
            tf_cn = TransformationData.from_kalibr(yaml_path, 'cam1', 'T_cn_imu', CoordinateFrame.FLU)
            self.assertEqual((tf_cn.frame_id, tf_cn.child_frame_id), ('cam1', 'imu'))
            tf_multi = TransformationData.from_kalibr(yaml_path, 'cam1', 'T_cam_imu_body', CoordinateFrame.FLU)
            self.assertEqual((tf_multi.frame_id, tf_multi.child_frame_id), ('cam1', 'imu_body'))

            with self.assertRaisesRegex(ValueError, r"Expected 4x4 transformation matrix, got \(3, 4\)"):
                TransformationData.from_kalibr(yaml_path, 'cam1', 'T_cam_bad', CoordinateFrame.FLU)
            with self.assertRaisesRegex(KeyError, "Camera 'cam0' not found"):
                TransformationData.from_kalibr(yaml_path, 'cam0', 'T_imu_cam', CoordinateFrame.FLU)

    def test_from_GrAco_yaml_non_4x4_raises(self):
        """ from_GrAco_yaml rejects a transform whose rows/cols are not 4x4, and missing keys. """
        yaml_text: str = "T_Imu_Lidar:\n  rows: 3\n  cols: 4\n  data: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]\n"
        with tempfile.TemporaryDirectory() as tmp_dir:
            yaml_path = Path(tmp_dir) / 'graco.yaml'
            yaml_path.write_text(yaml_text)
            with self.assertRaisesRegex(ValueError, "Expected 4x4 transformation matrix, got 3x4"):
                TransformationData.from_GrAco_yaml(yaml_path, 'T_Imu_Lidar')
            with self.assertRaisesRegex(KeyError, "Transform 'T_Imu_Cam' not found"):
                TransformationData.from_GrAco_yaml(yaml_path, 'T_Imu_Cam')

    def test_from_matrix_non_4x4_raises(self):
        """ from_matrix rejects non-4x4 input. """
        with self.assertRaisesRegex(ValueError, "Transformation matrix must be 4x4."):
            TransformationData.from_matrix('a', 'b', np.eye(3), CoordinateFrame.FLU)

    def test_optical_wrt_camera_all_frames(self):
        """ optical_wrt_camera returns pure rotations (golden quaternions) for NED/FLU/ENU; others raise. """
        expected = {CoordinateFrame.NED: [0.5, 0.5, 0.5, 0.5],
                    CoordinateFrame.FLU: [0.5, -0.5, 0.5, -0.5],
                    CoordinateFrame.ENU: [0.7071067811865475, 0.0, 0.0, -0.7071067811865475]}

        # Independent check: optical +z (forward) maps to each frame's forward axis
        forward = {CoordinateFrame.NED: [1, 0, 0], CoordinateFrame.FLU: [1, 0, 0], CoordinateFrame.ENU: [0, 1, 0]}
        for frame, quat in expected.items():
            tf = TransformationData.optical_wrt_camera(frame)
            self.assertEqual((tf.frame_id, tf.child_frame_id, tf.frame), ('camera', 'optical', frame))
            np.testing.assert_array_equal(tf.translation, np.zeros(3))
            np.testing.assert_array_equal(tf.orientation, quat)
            np.testing.assert_allclose(R.from_quat(tf.orientation).apply([0, 0, 1]), forward[frame], atol=1e-12)

        tf_named = TransformationData.optical_wrt_camera(CoordinateFrame.FLU, 'cam', 'cam_optical')
        self.assertEqual((tf_named.frame_id, tf_named.child_frame_id), ('cam', 'cam_optical'))
        with self.assertRaisesRegex(RuntimeError, "optical_wrt_camera not yet implemented"):
            TransformationData.optical_wrt_camera(CoordinateFrame.RDF)

    # ============================ Frame conversions ============================

    def test_to_coordinate_frame_same_frame_returns_copy(self):
        """ Converting into the current frame returns an equal, non-aliased copy. """
        tf = make_lock_transform()
        out = tf.to_coordinate_frame(CoordinateFrame.NED)
        self.assertIsNot(out.translation, tf.translation)
        self.assertIsNot(out.orientation, tf.orientation)
        np.testing.assert_array_equal(out.translation, tf.translation)
        np.testing.assert_array_equal(out.orientation, tf.orientation)
        out.translation[0] = 99.0
        self.assertEqual(tf.translation[0], 1.0)

    def test_to_coordinate_frame_ned_to_flu_exact_and_unsupported(self):
        """ NED -> FLU ROTATION/CHANGE_OF_BASIS goldens; other pairs raise NotImplementedError. """
        tf = make_lock_transform()
        rot = tf.to_coordinate_frame(CoordinateFrame.FLU, TransformType.ROTATION)
        self.assertEqual(rot.frame, CoordinateFrame.FLU)
        np.testing.assert_array_equal(rot.translation, [1.0, -2.0, -3.0])
        np.testing.assert_array_equal(rot.orientation, [0.9273618495495703, -0.3, -0.2, -0.1])
        cob = tf.to_coordinate_frame(CoordinateFrame.FLU, TransformType.CHANGE_OF_BASIS)
        np.testing.assert_array_equal(cob.translation, [1.0, -2.0, -3.0])
        np.testing.assert_array_equal(cob.orientation, [0.10000000000000002, 0.2, -0.3, 0.9273618495495703])

        # The original is untouched
        np.testing.assert_array_equal(tf.translation, [1.0, 2.0, 3.0])
        # Only NED -> FLU is supported; every other pair (incl. non-self-inverse ones) raises
        unsupported = [(CoordinateFrame.FLU, CoordinateFrame.NED), (CoordinateFrame.FLU, CoordinateFrame.ENU),
                       (CoordinateFrame.ENU, CoordinateFrame.FLU), (CoordinateFrame.NED, CoordinateFrame.ENU)]
        for src, dst in unsupported:
            with self.assertRaisesRegex(NotImplementedError, f"Transformation from {src} to {dst}"):
                make_lock_transform(src).to_coordinate_frame(dst)

    # ============================ Visualization ============================

    @unittest.mock.patch('robotdataprocess.data_types.TransformationData.plt')
    def test_visualize_axes_limits_and_show(self, mock_plt):
        """ visualize draws 3 axes per transform plus a shorter dark world frame and sets cubic limits. """
        mock_ax = mock_plt.figure.return_value.add_subplot.return_value
        tf1 = TransformationData('w', 'a', np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.0, 0.0, 1.0]),
                                 CoordinateFrame.FLU)
        tf2 = TransformationData('w', 'b', np.array([-1.0, 0.0, 0.5]),
                                 R.from_euler('z', 90, degrees=True).as_quat(), CoordinateFrame.FLU)
        TransformationData.visualize([tf1, tf2], axes_length=2.0)

        colors: List[str] = []
        lengths: List[float] = []
        for call in mock_ax.quiver.call_args_list:
            colors.append(call.kwargs['color'])
            lengths.append(call.kwargs['length'])
        self.assertEqual(colors, ['r', 'g', 'b', 'r', 'g', 'b', 'darkred', 'darkgreen', 'darkblue'])
        self.assertEqual(lengths, [2.0] * 6 + [1.5] * 3)
        self.assertEqual(tuple(mock_ax.quiver.call_args_list[0].args[:3]), (1.0, 2.0, 3.0))

        # Bounds over positions and unit-axis tips: min (-2, 0, 0), max (2, 3, 4) -> half range 2
        mock_ax.set_xlim.assert_called_once_with(-2.0, 2.0)
        mock_ax.set_ylim.assert_called_once_with(-0.5, 3.5)
        mock_ax.set_zlim.assert_called_once_with(0.0, 4.0)
        mock_ax.set_box_aspect.assert_called_once_with([1, 1, 1])
        mock_plt.show.assert_called_once()
        mock_plt.savefig.assert_not_called()

    @unittest.mock.patch('robotdataprocess.data_types.TransformationData.plt')
    def test_visualize_save_path_and_old_matplotlib(self, mock_plt):
        """ visualize saves instead of showing when save_path is given, tolerating no set_box_aspect. """
        mock_ax = mock_plt.figure.return_value.add_subplot.return_value
        mock_ax.set_box_aspect.side_effect = AttributeError
        TransformationData.visualize([make_lock_transform(CoordinateFrame.FLU)], save_path='/tmp/unused.png')
        mock_plt.savefig.assert_called_once_with('/tmp/unused.png')
        mock_plt.show.assert_not_called()
        self.assertEqual(mock_ax.quiver.call_count, 6)

    # ============================ ROS conversions ============================

    @unittest.skipIf(os.getenv("SKIP_ROS2_TESTS") == "True", "ROS2 not installed")
    def test_get_ros_msg_type_all_libs(self):
        """ get_ros_msg_type returns the TFMessage type for each library and raises for NONE. """
        import tf2_msgs.msg

        self.assertEqual(TransformationData.get_ros_msg_type(ROSMsgLibType.ROSBAGS), 'tf2_msgs/msg/TFMessage')
        self.assertIs(TransformationData.get_ros_msg_type(ROSMsgLibType.RCLPY), tf2_msgs.msg.TFMessage)
        with fake_rospy_modules() as fakes:
            self.assertIs(TransformationData.get_ros_msg_type(ROSMsgLibType.ROSPY), fakes['tf2_msgs.msg.TFMessage'])
        with self.assertRaisesRegex(NotImplementedError, "Unsupported ROSMsgLibType"):
            TransformationData.get_ros_msg_type(ROSMsgLibType.NONE)

    def test_get_ros_msg_rosbags_fractional_stamp(self):
        """ ROSBAGS TFMessage splits a fractional timestamp into sec/nanosec and uses float values. """
        msg = make_lock_transform().get_ros_msg(ROSMsgLibType.ROSBAGS)
        ts = msg.transforms[0]
        self.assertEqual((ts.header.stamp.sec, ts.header.stamp.nanosec), (5, 250000001))
        self.assertEqual([ts.transform.rotation.x, ts.transform.rotation.w], [0.1, 0.9273618495495703])

    @unittest.skipIf(os.getenv("SKIP_ROS2_TESTS") == "True", "ROS2 not installed")
    def test_get_ros_msg_rclpy_and_rospy(self):
        """ RCLPY builds a real TFMessage; ROSPY builds fake ROS1 messages with rospy.Time. """
        import tf2_msgs.msg

        tf = make_lock_transform()
        msg = tf.get_ros_msg(ROSMsgLibType.RCLPY)
        self.assertIsInstance(msg, tf2_msgs.msg.TFMessage)
        ts = msg.transforms[0]
        self.assertEqual((ts.header.stamp.sec, ts.header.stamp.nanosec), (5, 250000001))
        self.assertEqual((ts.header.frame_id, ts.child_frame_id), ('parent', 'child'))
        t = ts.transform.translation
        self.assertEqual([t.x, t.y, t.z], [1.0, 2.0, 3.0])
        q = ts.transform.rotation
        self.assertEqual([q.x, q.y, q.z, q.w], [0.1, -0.2, 0.3, 0.9273618495495703])

        with fake_rospy_modules() as fakes:
            msg = tf.get_ros_msg(ROSMsgLibType.ROSPY, 0)
            self.assertIsInstance(msg, fakes['tf2_msgs.msg.TFMessage'])
            ts = msg.transforms[0]
            self.assertIsInstance(ts.header.stamp, FakeRospyTime)
            self.assertEqual((ts.header.stamp.secs, ts.header.stamp.nsecs), (5, 250000001))
            self.assertEqual((ts.header.frame_id, ts.child_frame_id), ('parent', 'child'))
            self.assertEqual([ts.transform.translation.x, ts.transform.translation.z], [1.0, 3.0])
            self.assertEqual([ts.transform.rotation.y, ts.transform.rotation.w], [-0.2, 0.9273618495495703])


if __name__ == "__main__":
    unittest.main()
