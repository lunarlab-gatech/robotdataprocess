from contextlib import contextmanager
from decimal import Decimal
import numpy as np
import os
from pathlib import Path
from robotdataprocess import CoordinateFrame
from robotdataprocess.data_types.Data import ROSMsgLibType
from robotdataprocess.data_types.OdometryData import OdometryData, PATH_SLICE_STEP
from robotdataprocess.utils.ModuleImporter import ModuleImporter
import tempfile
import test_OdometryData
import types
from typing import Dict, Iterator, List
import unittest
import unittest.mock

FAKE_ROS1_ATTRS = [
    ('geometry_msgs.msg', 'Point'), ('geometry_msgs.msg', 'Pose'), ('geometry_msgs.msg', 'PoseStamped'),
    ('geometry_msgs.msg', 'PoseWithCovariance'), ('geometry_msgs.msg', 'Quaternion'),
    ('geometry_msgs.msg', 'Transform'), ('geometry_msgs.msg', 'TransformStamped'),
    ('geometry_msgs.msg', 'TwistWithCovariance'), ('geometry_msgs.msg', 'Vector3'),
    ('maplab_msgs.msg', 'OdometryWithImuBiases'), ('nav_msgs.msg', 'Odometry'), ('nav_msgs.msg', 'Path'),
    ('sensor_msgs.msg', 'Imu'), ('std_msgs.msg', 'Header'), ('tf2_msgs.msg', 'TFMessage'),
]


class FakeRosMsg:
    """ Stand-in for a ROS1 message: unknown attributes are created as nested FakeRosMsg on first access. """

    def __getattr__(self, name: str):
        if name.startswith('__'):
            raise AttributeError(name)
        child: FakeRosMsg = FakeRosMsg()
        setattr(self, name, child)
        return child


class FakeRospyTime:
    """ Records the secs/nsecs a rospy.Time was constructed with. """

    def __init__(self, secs: int, nsecs: int):
        self.secs: int = secs
        self.nsecs: int = nsecs


@contextmanager
def fake_rospy_modules() -> Iterator[Dict[str, type]]:
    """
    Temporarily serves fake ROS1 message classes and a fake ``rospy`` from ModuleImporter's caches,
    since rospy/ROS1 messages are not installed here. Yields a dict of "module.attr" -> fake class.
    """
    fakes: Dict[str, type] = {}
    for module_path, attr in FAKE_ROS1_ATTRS:
        fakes[f"{module_path}.{attr}"] = type(attr, (FakeRosMsg,), {})
    fake_rospy = types.SimpleNamespace(Time=FakeRospyTime)
    with unittest.mock.patch.dict(ModuleImporter._attr_cache, fakes), \
         unittest.mock.patch.dict(ModuleImporter._module_cache, {'rospy': fake_rospy}):
        yield fakes


def make_lock_odom(num: int = 3) -> OdometryData:
    """ Builds an OdometryData with fractional timestamps (12.345678901 + i) and asymmetric poses. """
    timestamps: List[Decimal] = []
    positions: List[List[float]] = []
    orientations: List[List[float]] = []
    for i in range(num):
        timestamps.append(Decimal('12.345678901') + i)
        positions.append([1.5 + i, -2.25 * (i + 1), 0.125 * i])
        orientations.append([0.1, -0.2, 0.3, 0.9273618495495703])
    return OdometryData('odom', 'base_link', timestamps, np.array(positions), np.array(orientations),
                        CoordinateFrame.FLU)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestOdometryDataLock(unittest.TestCase):
    """ Locks OdometryData construction, ROS1 loading, and ROS message conversion for every library. """

    # ============================ Construction ============================

    def test_init_length_mismatch_raises(self):
        """ __init__ rejects positions/orientations whose length differs from timestamps. """
        with self.assertRaisesRegex(ValueError, "Lengths of timestamp, position, and orientation"):
            OdometryData('o', 'c', [Decimal('1'), Decimal('2')], np.zeros((1, 3)), np.zeros((2, 4)),
                         CoordinateFrame.FLU)
        with self.assertRaisesRegex(ValueError, "Lengths of timestamp, position, and orientation"):
            OdometryData('o', 'c', [Decimal('1'), Decimal('2')], np.zeros((2, 3)), np.zeros((3, 4)),
                         CoordinateFrame.FLU)

    def test_extract_seconds_and_nanoseconds_exact(self):
        """ Timestamps split into integer seconds and a Decimal nanosecond part. """
        odom = make_lock_odom()
        seconds, nanoseconds = odom._extract_seconds_and_nanoseconds(2)
        self.assertEqual(seconds, 14)
        self.assertIsInstance(nanoseconds, Decimal)
        self.assertEqual(nanoseconds, Decimal('345678901'))

    def test_from_csv_reorder_data_forwarded(self):
        """ OdometryData.from_csv forwards reorder_data, sorting rows by timestamp with their poses. """
        csv_text: str = "t,x,y,z,qw,qx,qy,qz\n3.5,7,8,9,1,0,0,0\n1.25,1,2,3,0.5,0.5,0.5,0.5\n2.0,4,5,6,0,1,0,0\n"
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / 'unsorted.csv'
            csv_path.write_text(csv_text)
            with unittest.mock.patch('builtins.print'):
                odom = OdometryData.from_csv(csv_path, 'odom', 'body', CoordinateFrame.FLU, True,
                                             reorder_data=True)
        self.assertEqual((odom.frame_id, odom.child_frame_id), ('odom', 'body'))
        self.assertEqual([str(t) for t in odom.timestamps], ['1.25', '2.0', '3.5'])
        self.assertEqual([str(v) for v in odom.positions[:, 0]], ['1', '4', '7'])
        self.assertEqual([str(v) for v in odom.orientations[:, 3]], ['0.5', '0.0', '1.0'])

    # ============================ ROS1 bags ============================

    def test_from_ros1_bag_exact_values_and_errors(self):
        """ from_ros1_bag stores Decimal(float) poses and sec + nsec*1e-9 stamps; bad type/topic raise. """
        positions: np.ndarray = np.array([[1.1, -2.2, 3.3], [4.4, 5.5, -6.6]])
        orientations: np.ndarray = np.array([[0.0, 0.0, 0.0, 1.0], [0.5, -0.5, 0.5, 0.5]])
        with tempfile.TemporaryDirectory() as tmp_dir:
            bag_path = Path(tmp_dir) / 'odom.bag'
            test_OdometryData.TestOdometryData._write_ros1_odom_bag(
                self, bag_path, '/odom', 'map', 'body', [1.25, 2.000000001], positions, orientations)

            odom = OdometryData.from_ros1_bag(bag_path, '/odom', CoordinateFrame.NED, child_frame_id='ignored')
            self.assertEqual(odom.frame_id, 'map')
            self.assertEqual(odom.child_frame_id, 'body')
            self.assertEqual(odom.frame, CoordinateFrame.NED)
            self.assertEqual([str(t) for t in odom.timestamps], ['1.250000000', '2.000000001'])
            for i in range(2):
                for j in range(3):
                    self.assertEqual(odom.positions[i][j], Decimal(float(positions[i][j])))
                for j in range(4):
                    self.assertEqual(odom.orientations[i][j], Decimal(float(orientations[i][j])))

            with self.assertRaisesRegex(ValueError, "Unsupported msg_type for OdometryData.from_ros1_bag: 'Twist'"):
                OdometryData.from_ros1_bag(bag_path, '/odom', CoordinateFrame.FLU, msg_type='Twist')
            with self.assertRaisesRegex(ValueError, "Topic '/missing' not found in bag"):
                OdometryData.from_ros1_bag(bag_path, '/missing', CoordinateFrame.FLU)

    # ============================ get_ros_msg_type ============================

    def test_get_ros_msg_type_rosbags(self):
        """ ROSBAGS returns message type strings, and rejects unsupported names. """
        self.assertEqual(OdometryData.get_ros_msg_type(ROSMsgLibType.ROSBAGS), 'nav_msgs/msg/Odometry')
        self.assertEqual(OdometryData.get_ros_msg_type(ROSMsgLibType.ROSBAGS, "Path"), 'nav_msgs/msg/Path')
        self.assertEqual(OdometryData.get_ros_msg_type(ROSMsgLibType.ROSBAGS, "TFMessage"),
                         'tf2_msgs/msg/TFMessage')
        with self.assertRaisesRegex(ValueError, "Unsupported msg_type for OdometryData: Imu"):
            OdometryData.get_ros_msg_type(ROSMsgLibType.ROSBAGS, "Imu")
        with self.assertRaises(ValueError):
            OdometryData.get_ros_msg_type(ROSMsgLibType.ROSBAGS, "maplab_msg/OdometryWithImuBiases")

    @unittest.skipIf(os.getenv("SKIP_ROS2_TESTS") == "True", "ROS2 not installed")
    def test_get_ros_msg_type_rclpy(self):
        """ RCLPY returns the real ROS2 classes, and rejects maplab and unknown names. """
        import nav_msgs.msg
        import tf2_msgs.msg

        self.assertIs(OdometryData.get_ros_msg_type(ROSMsgLibType.RCLPY, "Odometry"), nav_msgs.msg.Odometry)
        self.assertIs(OdometryData.get_ros_msg_type(ROSMsgLibType.RCLPY, "Path"), nav_msgs.msg.Path)
        self.assertIs(OdometryData.get_ros_msg_type(ROSMsgLibType.RCLPY, "TFMessage"), tf2_msgs.msg.TFMessage)
        with self.assertRaisesRegex(ValueError, "Unsupported msg_type for OdometryData: maplab"):
            OdometryData.get_ros_msg_type(ROSMsgLibType.RCLPY, "maplab_msg/OdometryWithImuBiases")

    def test_get_ros_msg_type_rospy_and_none(self):
        """ ROSPY resolves Odometry/maplab/Path/TFMessage; NONE raises NotImplementedError. """
        with fake_rospy_modules() as fakes:
            self.assertIs(OdometryData.get_ros_msg_type(ROSMsgLibType.ROSPY, "Odometry"),
                          fakes['nav_msgs.msg.Odometry'])
            self.assertIs(OdometryData.get_ros_msg_type(ROSMsgLibType.ROSPY, "maplab_msg/OdometryWithImuBiases"),
                          fakes['maplab_msgs.msg.OdometryWithImuBiases'])
            self.assertIs(OdometryData.get_ros_msg_type(ROSMsgLibType.ROSPY, "Path"), fakes['nav_msgs.msg.Path'])
            self.assertIs(OdometryData.get_ros_msg_type(ROSMsgLibType.ROSPY, "TFMessage"),
                          fakes['tf2_msgs.msg.TFMessage'])
            with self.assertRaisesRegex(ValueError, "Unsupported msg_type for OdometryData: Imu"):
                OdometryData.get_ros_msg_type(ROSMsgLibType.ROSPY, "Imu")
        with self.assertRaisesRegex(NotImplementedError, "Unsupported ROSMsgLibType"):
            OdometryData.get_ros_msg_type(ROSMsgLibType.NONE)

    # ============================ get_ros_msg ============================

    def test_get_ros_msg_index_bounds(self):
        """ Indices -1 and len() raise IndexError; 0 and len()-1 are accepted. """
        odom = make_lock_odom()
        for bad in (-1, 3):
            with self.assertRaisesRegex(IndexError, f"Index {bad} is out of bounds!"):
                odom.get_ros_msg(ROSMsgLibType.ROSBAGS, bad)
        self.assertEqual(odom.get_ros_msg(ROSMsgLibType.ROSBAGS, 0).header.stamp.sec, 12)
        self.assertEqual(odom.get_ros_msg(ROSMsgLibType.ROSBAGS, 2).header.stamp.sec, 14)

    def test_get_ros_msg_unsupported_types_raise(self):
        """ Unknown msg_type raises ValueError for each library; NONE raises NotImplementedError. """
        odom = make_lock_odom()
        with self.assertRaisesRegex(ValueError, "Imu with ROSMsgLibType.ROSBAGS"):
            odom.get_ros_msg(ROSMsgLibType.ROSBAGS, 0, "Imu")
        with self.assertRaisesRegex(ValueError, "Imu with ROSMsgLibType.ROSPY or ROSMsgLibType.RCLPY"):
            odom.get_ros_msg(ROSMsgLibType.RCLPY, 0, "Imu")
        with self.assertRaisesRegex(ValueError, "not supported for RCLPY"):
            odom.get_ros_msg(ROSMsgLibType.RCLPY, 0, "maplab_msg/OdometryWithImuBiases")
        with self.assertRaisesRegex(NotImplementedError, "Unsupported ROSMsgLibType"):
            odom.get_ros_msg(ROSMsgLibType.NONE, 0)

    def test_get_ros_msg_rosbags_odometry_exact(self):
        """ ROSBAGS Odometry carries the Decimal pose values unconverted and zero twist/covariances. """
        odom = make_lock_odom()
        msg = odom.get_ros_msg(ROSMsgLibType.ROSBAGS, 1)
        self.assertEqual(msg.header.stamp.sec, 13)
        self.assertEqual(msg.header.stamp.nanosec, 345678901)
        self.assertEqual(msg.header.frame_id, 'odom')
        self.assertEqual(msg.child_frame_id, 'base_link')
        pos = msg.pose.pose.position
        self.assertEqual([pos.x, pos.y, pos.z], [Decimal('2.5'), Decimal('-4.5'), Decimal('0.125')])
        self.assertIsInstance(pos.x, Decimal)
        ori = msg.pose.pose.orientation
        self.assertEqual([ori.x, ori.y, ori.z, ori.w],
                         [Decimal('0.1'), Decimal('-0.2'), Decimal('0.3'), Decimal('0.9273618495495703')])
        np.testing.assert_array_equal(msg.pose.covariance, np.zeros(36))
        np.testing.assert_array_equal(msg.twist.covariance, np.zeros(36))
        self.assertEqual([msg.twist.twist.linear.x, msg.twist.twist.angular.z], [0, 0])

    def test_get_ros_msg_rosbags_path_slicing_and_cache(self):
        """ ROSBAGS Path holds every PATH_SLICE_STEP-th cached pose up to and including index i. """
        self.assertEqual(PATH_SLICE_STEP, 40)
        odom = make_lock_odom(85)
        expected_counts: Dict[int, int] = {0: 1, 39: 1, 40: 2, 41: 2, 80: 3, 84: 3}
        for i, count in expected_counts.items():
            msg = odom.get_ros_msg(ROSMsgLibType.ROSBAGS, i, "Path")
            self.assertEqual(len(msg.poses), count)
            self.assertEqual(msg.header.stamp.sec, 12 + i)
            self.assertEqual(msg.header.stamp.nanosec, 345678901)
        self.assertEqual(len(odom.poses), 85)

        # Poses keep their own stamps and the Decimal positions, at indices 0, 40, 80
        msg = odom.get_ros_msg(ROSMsgLibType.ROSBAGS, 84, "Path")
        stamps: List[int] = []
        xs: List[Decimal] = []
        for pose in msg.poses:
            stamps.append(pose.header.stamp.sec)
            xs.append(pose.pose.position.x)
        self.assertEqual(stamps, [12, 52, 92])
        self.assertEqual(xs, [Decimal('1.5'), Decimal('41.5'), Decimal('81.5')])

        # The cache is reused while its length matches, and cleared by mutation
        odom.poses[0] = 'cached'
        self.assertEqual(odom.get_ros_msg(ROSMsgLibType.ROSBAGS, 0, "Path").poses, ['cached'])
        odom.crop_data(Decimal('0'))
        self.assertEqual(odom.poses, [])

    @unittest.skipIf(os.getenv("SKIP_ROS2_TESTS") == "True", "ROS2 not installed")
    def test_get_ros_msg_rclpy_odometry_and_tf(self):
        """ RCLPY Odometry/TFMessage are real ROS2 messages with float values and split stamps. """
        import geometry_msgs.msg
        import nav_msgs.msg
        import tf2_msgs.msg

        odom = make_lock_odom()
        msg = odom.get_ros_msg(ROSMsgLibType.RCLPY, 2)
        self.assertIsInstance(msg, nav_msgs.msg.Odometry)
        self.assertEqual((msg.header.stamp.sec, msg.header.stamp.nanosec), (14, 345678901))
        self.assertEqual(msg.header.frame_id, 'odom')
        self.assertEqual(msg.child_frame_id, 'base_link')
        pos = msg.pose.pose.position
        self.assertEqual([pos.x, pos.y, pos.z], [3.5, -6.75, 0.25])
        ori = msg.pose.pose.orientation
        self.assertEqual([ori.x, ori.y, ori.z, ori.w], [0.1, -0.2, 0.3, 0.9273618495495703])
        np.testing.assert_array_equal(msg.pose.covariance, np.zeros(36))
        self.assertEqual([msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.angular.z],
                         [0.0, 0.0, 0.0])

        tf_msg = odom.get_ros_msg(ROSMsgLibType.RCLPY, 1, "TFMessage")
        self.assertIsInstance(tf_msg, tf2_msgs.msg.TFMessage)
        self.assertEqual(len(tf_msg.transforms), 1)
        ts = tf_msg.transforms[0]
        self.assertIsInstance(ts, geometry_msgs.msg.TransformStamped)
        self.assertEqual((ts.header.stamp.sec, ts.header.stamp.nanosec), (13, 345678901))
        self.assertEqual((ts.header.frame_id, ts.child_frame_id), ('odom', 'base_link'))
        t = ts.transform.translation
        self.assertEqual([t.x, t.y, t.z], [2.5, -4.5, 0.125])
        q = ts.transform.rotation
        self.assertEqual([q.x, q.y, q.z, q.w], [0.1, -0.2, 0.3, 0.9273618495495703])

    @unittest.skipIf(os.getenv("SKIP_ROS2_TESTS") == "True", "ROS2 not installed")
    def test_get_ros_msg_rclpy_path_stamps_all_poses_with_index_i(self):
        """ RCLPY Path caches PoseStamped messages, all stamped with the time of the first requested index. """
        import nav_msgs.msg

        odom = make_lock_odom(45)
        msg = odom.get_ros_msg(ROSMsgLibType.RCLPY, 41, "Path")
        self.assertIsInstance(msg, nav_msgs.msg.Path)
        self.assertEqual((msg.header.stamp.sec, msg.header.stamp.nanosec), (53, 345678901))
        self.assertEqual(msg.header.frame_id, 'odom')
        self.assertEqual(len(msg.poses), 2)
        self.assertEqual(len(odom.poses_rclpy), 45)
        self.assertEqual([msg.poses[0].pose.position.x, msg.poses[1].pose.position.x], [1.5, 41.5])
        self.assertEqual(msg.poses[1].pose.orientation.w, 0.9273618495495703)
        self.assertEqual(msg.poses[1].header.frame_id, 'odom')

        # NOTE: locks current behaviour; suspected bug: each cached pose uses index i's stamp, not its own (j)
        self.assertEqual(msg.poses[0].header.stamp.sec, 53)
        self.assertEqual(msg.poses[1].header.stamp.sec, 53)

        # Cache is reused on later calls, so earlier stamps persist
        msg2 = odom.get_ros_msg(ROSMsgLibType.RCLPY, 0, "Path")
        self.assertEqual(len(msg2.poses), 1)
        self.assertEqual(msg2.header.stamp.sec, 12)
        self.assertEqual(msg2.poses[0].header.stamp.sec, 53)

    def test_get_ros_msg_rospy_all_types(self):
        """ ROSPY Odometry/maplab/Path/TFMessage populate fake ROS1 messages with float values and rospy.Time. """
        odom = make_lock_odom(42)
        with fake_rospy_modules() as fakes:
            msg = odom.get_ros_msg(ROSMsgLibType.ROSPY, 1)
            self.assertIsInstance(msg, fakes['nav_msgs.msg.Odometry'])
            self.assertIsInstance(msg.header.stamp, FakeRospyTime)
            self.assertEqual((msg.header.stamp.secs, msg.header.stamp.nsecs), (13, 345678901))
            self.assertEqual((msg.header.frame_id, msg.child_frame_id), ('odom', 'base_link'))
            pos = msg.pose.pose.position
            self.assertEqual([pos.x, pos.y, pos.z], [2.5, -4.5, 0.125])
            self.assertIsInstance(pos.x, float)
            ori = msg.pose.pose.orientation
            self.assertEqual([ori.x, ori.y, ori.z, ori.w], [0.1, -0.2, 0.3, 0.9273618495495703])
            np.testing.assert_array_equal(msg.twist.covariance, np.zeros(36))
            self.assertEqual(msg.twist.twist.angular.z, 0.0)

            maplab = odom.get_ros_msg(ROSMsgLibType.ROSPY, 2, "maplab_msg/OdometryWithImuBiases")
            self.assertIsInstance(maplab, fakes['maplab_msgs.msg.OdometryWithImuBiases'])
            self.assertEqual((maplab.header.stamp.secs, maplab.header.stamp.nsecs), (14, 345678901))
            self.assertEqual(maplab.pose.pose.position.y, -6.75)
            self.assertEqual(maplab.pose.pose.orientation.w, 0.9273618495495703)
            self.assertEqual([maplab.accel_bias.x, maplab.gyro_bias.z, maplab.odometry_state], [0.0, 0.0, 0])
            self.assertEqual(maplab.child_frame_id, 'base_link')

            path = odom.get_ros_msg(ROSMsgLibType.ROSPY, 41, "Path")
            self.assertIsInstance(path, fakes['nav_msgs.msg.Path'])
            self.assertEqual((path.header.stamp.secs, path.header.stamp.nsecs), (53, 345678901))
            self.assertEqual(len(path.poses), 2)
            self.assertEqual(path.poses[1].pose.position.x, 41.5)
            # NOTE: locks current behaviour; suspected bug: each cached pose uses index i's stamp, not its own (j)
            self.assertEqual(path.poses[0].header.stamp.secs, 53)

            tf_msg = odom.get_ros_msg(ROSMsgLibType.ROSPY, 0, "TFMessage")
            self.assertIsInstance(tf_msg, fakes['tf2_msgs.msg.TFMessage'])
            ts = tf_msg.transforms[0]
            self.assertEqual((ts.header.stamp.secs, ts.header.stamp.nsecs), (12, 345678901))
            self.assertEqual((ts.header.frame_id, ts.child_frame_id), ('odom', 'base_link'))
            self.assertEqual([ts.transform.translation.x, ts.transform.translation.y], [1.5, -2.25])
            self.assertEqual(ts.transform.rotation.z, 0.3)


if __name__ == "__main__":
    unittest.main()
