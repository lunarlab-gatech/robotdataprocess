from decimal import Decimal
import numpy as np
import os
from pathlib import Path
from robotdataprocess import CoordinateFrame
from robotdataprocess.data_types.Data import ROSMsgLibType
from robotdataprocess.data_types.ImuData import ImuData
from scipy.spatial.transform import Rotation as R
import tempfile
import test_ImuData
from test_OdometryData_lock import fake_rospy_modules, FakeRospyTime
from typing import List, Optional
import unittest
import unittest.mock

TS_STRS = ['0', '0.5', '1.25']
GRAVITY = 9.80665


def make_lock_imu(frame: CoordinateFrame = CoordinateFrame.FLU, with_ori: bool = True) -> ImuData:
    """ Builds a 3-sample IMU whose gravity term cancels exactly, with a 90deg-yaw first orientation. """
    sign: float = 1.0 if frame == CoordinateFrame.FLU else -1.0
    lin_acc: np.ndarray = np.array([[1.0, -2.0, sign * GRAVITY], [0.5, 0.25, sign * GRAVITY + 1.0], [7.0, 7.0, 7.0]])
    ang_vel: np.ndarray = np.array([[0.0, 0.0, 1.0], [0.2, 0.0, 0.0], [0.0, 0.0, 0.0]])
    ori: Optional[np.ndarray] = None
    if with_ori:
        ori = np.array([R.from_euler('z', 90, degrees=True).as_quat(), [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    timestamps: List[Decimal] = [Decimal(s) for s in TS_STRS]
    return ImuData('imu', frame, timestamps, lin_acc, ang_vel, ori)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestImuDataLock(unittest.TestCase):
    """ Locks ImuData validation, equality, cropping, integration and ROS conversions. """

    def test_init_length_mismatch_raises(self):
        """ __init__ rejects lin_acc, ang_vel or orientation arrays of the wrong length. """
        ts: List[Decimal] = [Decimal('0'), Decimal('1')]
        bad_inputs = [(np.zeros((1, 3)), np.zeros((2, 3)), None),
                      (np.zeros((2, 3)), np.zeros((3, 3)), None),
                      (np.zeros((2, 3)), np.zeros((2, 3)), np.zeros((1, 4)))]
        for lin_acc, ang_vel, ori in bad_inputs:
            with self.assertRaisesRegex(ValueError, "Lengths of timestamp, lin_acc, ang_vel, and orientation"):
                ImuData('imu', CoordinateFrame.FLU, ts, lin_acc, ang_vel, ori)

    def test_round_timestamps_uses_cache_hook(self):
        """ round_timestamps quantizes with half-even rounding (cache hook is a no-op). """
        imu = make_lock_imu()
        imu.round_timestamps(1)
        self.assertEqual([str(t) for t in imu.timestamps], ['0.0', '0.5', '1.2'])

    def test_eq_frame_id_and_none_orientations(self):
        """ __eq__ short-circuits on frame_id and treats two None orientations as equal. """
        imu = make_lock_imu(with_ori=False)
        self.assertEqual(imu, make_lock_imu(with_ori=False))
        other = make_lock_imu(with_ori=False)
        other.frame_id = 'other'
        self.assertNotEqual(imu, other)

    def test_crop_data_with_orientations_open_end(self):
        """ crop_data with end=None keeps samples >= start across every array including orientations. """
        imu = make_lock_imu()
        imu.crop_data(Decimal('0.5'))
        self.assertEqual([str(t) for t in imu.timestamps], ['0.5', '1.25'])
        np.testing.assert_array_equal(imu.lin_acc[:, 0], [Decimal('0.5'), Decimal('7.0')])
        np.testing.assert_array_equal(imu.orientations, np.array([[Decimal('0.0')] * 3 + [Decimal('1.0')]] * 2))

        imu = make_lock_imu()
        imu.crop_data(Decimal('0'), Decimal('0.5'))
        self.assertEqual([str(t) for t in imu.timestamps], ['0', '0.5'])
        self.assertEqual(len(imu.orientations), 2)

    @unittest.mock.patch('robotdataprocess.data_types.ImuData.plt')
    def test_visualize_single_column_wraps_axes(self, mock_plt):
        """ With single-column data, subplots' lone axis is wrapped into a list. """
        ax = unittest.mock.MagicMock()
        mock_plt.subplots.return_value = (unittest.mock.MagicMock(), ax)
        ts: List[Decimal] = [Decimal('1'), Decimal('2'), Decimal('3')]
        col: np.ndarray = np.array([[0.5], [1.5], [2.5]])
        imu = ImuData('imu', CoordinateFrame.FLU, ts, col, col, col)
        imu.visualize(1.5, 3.0)
        self.assertEqual(ax.plot.call_count, 3)
        times, values = ax.plot.call_args_list[0].args
        np.testing.assert_array_equal(times, [0.0, 1.0])
        np.testing.assert_array_equal(values, [1.5, 2.5])
        labels: List[str] = []
        for call in ax.plot.call_args_list:
            labels.append(call.kwargs['label'])
        self.assertEqual(labels, ['x', 'roll', 'x'])
        self.assertEqual(mock_plt.show.call_count, 3)

    # ============================ Integration ============================

    def test_to_PathData_from_orientations_flu_and_ned(self):
        """ Euler integration with stored orientations matches a hand computation in FLU and NED. """
        for frame in (CoordinateFrame.FLU, CoordinateFrame.NED):
            with self.subTest(frame=frame):
                imu = make_lock_imu(frame)
                with unittest.mock.patch('builtins.print'):
                    p = imu.to_PathData(np.array([1.0, 2.0, 3.0]), np.array([0.5, 0.0, 0.0]),
                                        np.array([0.0, 0.0, 0.0, 1.0]), False)
                self.assertEqual(p.frame, frame)
                self.assertEqual(p.frame_id, 'imu')
                np.testing.assert_array_equal(p.timestamps, imu.timestamps)

                # Step 1 (dt 0.5): a = Rz90 [1, -2, 0] = [2, 1, 0]; step 2 (dt 0.75): a = [0.5, 0.25, 1]
                expected = [['1.0', '2.0', '3.0'], ['1.5', '2.125', '3.0'], ['2.765625', '2.5703125', '3.28125']]
                actual: List[List[str]] = []
                for row in p.positions:
                    actual.append([str(v) for v in row])
                self.assertEqual(actual, expected)
                self.assertEqual([str(v) for v in p.orientations[0]],
                                 ['0.0', '0.0', '0.7071067811865475', '0.7071067811865476'])

    def test_to_PathData_from_angular_velocity_golden(self):
        """ Integrating angular velocity is locked bit-exactly; the gravity sign differs only in last bits. """
        expected_z = {CoordinateFrame.FLU: '3.2812500000000004', CoordinateFrame.NED: '3.2812499999999996'}
        for frame, z in expected_z.items():
            with self.subTest(frame=frame):
                imu = make_lock_imu(frame)
                with unittest.mock.patch('builtins.print'):
                    p = imu.to_PathData(np.array([1.0, 2.0, 3.0]), np.array([0.5, 0.0, 0.0]),
                                        np.array([0.0, 0.0, 0.0, 1.0]), True)
                self.assertEqual([str(v) for v in p.positions[1]], ['1.375', '1.75', '3.0'])
                self.assertEqual([str(v) for v in p.positions[2]], ['2.2147004395827254', '1.129124240249133', z])
                self.assertEqual([str(v) for v in p.orientations[1]],
                                 ['0.0', '0.0', '0.24740395925452296', '0.9689124217106448'])
                self.assertEqual([str(v) for v in p.orientations[2]],
                                 ['0.07260032413170252', '0.018537906245058883', '0.24670846172529848',
                                  '0.9661886326598746'])

                # Independent check: 1 rad/s yaw for 0.5 s gives a 0.5 rad yaw
                yaw: float = R.from_quat(p.orientations[1].astype(float)).as_euler('xyz')[2]
                self.assertAlmostEqual(yaw, 0.5, places=12)

    def test_to_PathData_single_sample(self):
        """ A single sample returns just the initial pose. """
        imu = ImuData('imu', CoordinateFrame.FLU, [Decimal('4')], np.zeros((1, 3)), np.zeros((1, 3)), None)
        with unittest.mock.patch('builtins.print'):
            p = imu.to_PathData(np.array([1.0, -1.0, 2.0]), np.zeros(3), np.array([0.0, 0.0, 0.6, 0.8]), True)
        self.assertEqual([str(v) for v in p.positions[0]], ['1.0', '-1.0', '2.0'])
        self.assertEqual([str(v) for v in p.orientations[0]], ['0.0', '0.0', '0.6', '0.8'])

    # ============================ ROS conversions ============================

    @unittest.skipIf(os.getenv("SKIP_ROS2_TESTS") == "True", "ROS2 not installed")
    def test_get_ros_msg_type_all_libs(self):
        """ get_ros_msg_type returns Imu for each library and raises for NONE. """
        import sensor_msgs.msg

        self.assertEqual(ImuData.get_ros_msg_type(ROSMsgLibType.ROSBAGS), 'sensor_msgs/msg/Imu')
        self.assertIs(ImuData.get_ros_msg_type(ROSMsgLibType.RCLPY), sensor_msgs.msg.Imu)
        with fake_rospy_modules() as fakes:
            self.assertIs(ImuData.get_ros_msg_type(ROSMsgLibType.ROSPY), fakes['sensor_msgs.msg.Imu'])
        with self.assertRaisesRegex(NotImplementedError, "Unsupported ROSMsgLibType"):
            ImuData.get_ros_msg_type(ROSMsgLibType.NONE)

    def test_get_ros_msg_bounds_and_none(self):
        """ Out-of-range indices raise ValueError; NONE raises NotImplementedError. """
        imu = make_lock_imu()
        for bad in (-1, 3):
            with self.assertRaisesRegex(ValueError, f"Index {bad} is out of bounds!"):
                imu.get_ros_msg(ROSMsgLibType.ROSBAGS, bad)
        self.assertEqual(imu.get_ros_msg(ROSMsgLibType.ROSBAGS, 2).header.stamp.nanosec, 250000000)
        with self.assertRaisesRegex(NotImplementedError, "Unsupported ROSMsgLibType"):
            imu.get_ros_msg(ROSMsgLibType.NONE, 0)

    def test_from_ros1_bag_exact_stamps(self):
        """ from_ros1_bag builds stamps as sec + nanosec * 1e-9 exactly. """
        with tempfile.TemporaryDirectory() as tmp_dir:
            bag_path = Path(tmp_dir) / 'imu.bag'
            test_ImuData.TestImuData._write_ros1_imu_bag(
                self, bag_path, '/imu', 'imu', [1.25, 2.5], np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
                np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]), np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]))
            imu = ImuData.from_ros1_bag(bag_path, '/imu', 'imu')
        self.assertEqual([str(t) for t in imu.timestamps], ['1.250000000', '2.500000000'])

    def test_get_ros_msg_rosbags_without_orientation(self):
        """ ROSBAGS Imu without orientations uses identity with orientation_covariance[0] = -1. """
        msg = make_lock_imu(with_ori=False).get_ros_msg(ROSMsgLibType.ROSBAGS, 1)
        self.assertEqual([msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w], [0, 0, 0, 1])
        expected_cov: np.ndarray = np.zeros(9)
        expected_cov[0] = -1
        np.testing.assert_array_equal(msg.orientation_covariance, expected_cov)
        msg_ori = make_lock_imu().get_ros_msg(ROSMsgLibType.ROSBAGS, 1)
        np.testing.assert_array_equal(msg_ori.orientation_covariance, np.zeros(9))

    @unittest.skipIf(os.getenv("SKIP_ROS2_TESTS") == "True", "ROS2 not installed")
    def test_get_ros_msg_rclpy_with_and_without_orientation(self):
        """ RCLPY Imu carries orientation + zero covariance, or identity with covariance[0] = -1 when absent. """
        import sensor_msgs.msg

        msg = make_lock_imu().get_ros_msg(ROSMsgLibType.RCLPY, 2)
        self.assertIsInstance(msg, sensor_msgs.msg.Imu)
        self.assertEqual((msg.header.stamp.sec, msg.header.stamp.nanosec), (1, 250000000))
        self.assertEqual(msg.header.frame_id, 'imu')
        self.assertEqual([msg.orientation.x, msg.orientation.w], [0.0, 1.0])
        np.testing.assert_array_equal(msg.orientation_covariance, np.zeros(9))
        self.assertEqual([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z],
                         [7.0, 7.0, 7.0])

        msg = make_lock_imu(with_ori=False).get_ros_msg(ROSMsgLibType.RCLPY, 0)
        self.assertEqual([msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w],
                         [0.0, 0.0, 0.0, 1.0])
        expected_cov: np.ndarray = np.zeros(9)
        expected_cov[0] = -1
        np.testing.assert_array_equal(msg.orientation_covariance, expected_cov)
        self.assertEqual([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z], [0.0, 0.0, 1.0])
        self.assertEqual([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z],
                         [1.0, -2.0, GRAVITY])

    def test_get_ros_msg_rospy(self):
        """ ROSPY Imu uses rospy.Time and float values on fake ROS1 messages. """
        with fake_rospy_modules() as fakes:
            msg = make_lock_imu().get_ros_msg(ROSMsgLibType.ROSPY, 1)
            self.assertIsInstance(msg, fakes['sensor_msgs.msg.Imu'])
            self.assertIsInstance(msg.header.stamp, FakeRospyTime)
            self.assertEqual((msg.header.stamp.secs, msg.header.stamp.nsecs), (0, 500000000))
            self.assertEqual(msg.header.frame_id, 'imu')
            self.assertEqual([msg.angular_velocity.x, msg.linear_acceleration.y], [0.2, 0.25])
            self.assertEqual(msg.orientation.w, 1.0)


if __name__ == "__main__":
    unittest.main()
