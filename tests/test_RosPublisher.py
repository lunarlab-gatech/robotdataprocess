from decimal import Decimal
import inspect
from multiprocessing import Process
import numpy as np
import os
from pathlib import Path
from robotdataprocess import LiDARData, CoordinateFrame, ImuData, OdometryData
from robotdataprocess.data_loading.DataLoaderSLAM import DataLoaderSLAM
from robotdataprocess.data_loading.SensorCalibration import CameraType
from robotdataprocess.data_types.CameraData import CameraData
from robotdataprocess.data_types.Data import ROSMsgLibType
from robotdataprocess.data_types.SequentialData.SequentialData import SequentialData
from robotdataprocess.data_types.ImageData.ImageData import ImageData
from robotdataprocess.data_types.ImageData.ImageDataInMemory import ImageDataInMemory
from robotdataprocess.data_types.OdometryData import PATH_SLICE_STEP
from robotdataprocess.utils.ModuleImporter import ModuleImporter
import robotdataprocess.ros.RosPublisher as RosPublisherModule
from robotdataprocess.ros.RosPublisher import publish_data_ROS_multiprocess, publish_dataset_ROS
import signal
import struct
import subprocess
import time
from types import SimpleNamespace
from typing import Any, Callable, Optional
from numpy.typing import NDArray
import unittest
from unittest import mock

# Timeout in seconds for each sub-test process (subscriber + publisher) to complete
ROS1_SUBTEST_TIMEOUT = 30

@unittest.skipIf(os.getenv("SKIP_ROS2_TESTS") == "True", "ROS2 not installed")
class TestRosPublisher(unittest.TestCase):

    def util_ROS2_test(self, data: SequentialData, topic_class: Any, topic_name: str, 
                       msg_to_dict_fn: Callable, assert_data_dict_equal: Callable,
                       verbose: bool = False, data_msg_type:  Optional[str] = None):
        
        rclpy = ModuleImporter.get_module('rclpy')
        Node = ModuleImporter.get_module_attribute('rclpy.node', 'Node')

        # Create a ROS2 node to subscribe to the published topic
        class Listener(Node):
            def __init__(self):
                super().__init__('listener')
                self.subscription = self.create_subscription(topic_class, topic_name, self.callback, 10)
                self.msg_to_dict_fn = msg_to_dict_fn
                self.received = []
                self.get_logger().info(f"Listener initialized!")
            
            # Generic callback function to save recieved messages
            def callback(self, msg):
                self.received.append(msg_to_dict_fn(msg))
                self.get_logger().info(f"Received msg {len(self.received)-1} at time {self.received[-1]['stamp']}")

        
        # Launch the publisher we initialize rclpy (otherwise rclpy.init breaks process forking for ROS2)
        p = Process(target=publish_data_ROS_multiprocess, args=([data], [topic_name], [data_msg_type], [500], [1], 
                                                                ROSMsgLibType.RCLPY, False, verbose, 0.0, True))
        p.start()

        # Initialize ROS2 and create the listener node
        rclpy.init()
        node = Listener()

        # Start listening here and meanwhile launch the publisher 
        try:
            start_time = time.time()
            timeout_sec = 5.0
            while rclpy.ok() and (time.time() - start_time) < timeout_sec:
                rclpy.spin_once(node, timeout_sec=0.1)

            # Make sure we recieved at least one message
            self.assertTrue(len(node.received) > 0)

            # Make sure data is correct for each message we recieved
            data_ts_floats = data.timestamps.astype(float)
            for j in range(len(node.received)):
                stamp = node.received[j]['stamp']
                matches = np.where(np.isclose(data_ts_floats, stamp, atol=1e-6))[0]
                if matches.size > 0:
                    # Ensure that data matches the recieved msg dictionary
                    matched_index = int(matches[0])
                    assert_data_dict_equal(data, matched_index, node.received[j])
                else:
                    self.fail("Recieved ROS Message has a timestamp that doesn't match any of the sent messages!")

        finally:
            # ---------- Guaranteed cleanup ----------
            node.destroy_node()
            rclpy.shutdown()

        
    # TODO: _SingleDataPublisher.PublishMode.PUB_ALL is currently untested; add a
    # regression test (e.g. bursty IMU data) once there's time to verify it.
    def test__run_ROS2_publisher_process(self):
        """ Test that we can publish to ROS2 without losing data."""

        # ================== Test ImageData ================== 
        # Create an ImageDataInMemory object
        file_path = Path(Path('.'), 'tests', 'files', 'test_RosPublisher', 
                         'test__run_ROS2_publisher_process', 'ImageData').absolute()
        image_data = ImageDataInMemory.from_image_files(file_path, '/cam0')

        # Lazily import ROS2 libraries
        Image = ModuleImporter.get_module_attribute('sensor_msgs.msg', 'Image')

        # Write msg_to_dict function
        CvBridge = ModuleImporter.get_module_attribute('cv_bridge', 'CvBridge')
        bridge = CvBridge()
        def msg_to_dict_fn(msg: Image) -> dict:
            image: NDArray = bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            return {
                "image": image,
                "height": msg.height,
                "width": msg.width,
                "encoding": msg.encoding,
                "frame_id": msg.header.frame_id,
                "stamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            }

        # Write assert_data_dict_equal function
        def assert_data_dict_equal(data_sent: ImageData, matched_index: int, msg_recieved: dict):
            np.testing.assert_array_equal(data_sent.images[matched_index], msg_recieved["image"])
            np.testing.assert_equal(data_sent.height, msg_recieved["height"])
            np.testing.assert_equal(data_sent.width, msg_recieved["width"])
            np.testing.assert_equal(data_sent.encoding, ImageData.ImageEncoding.from_ros2_str(msg_recieved["encoding"]))
            np.testing.assert_equal(data_sent.frame_id, msg_recieved["frame_id"])
            np.testing.assert_almost_equal(float(data_sent.timestamps[matched_index]), msg_recieved["stamp"])

        # # Test that we can send data over ROS2 and get it back successfully
        p = Process(target=self.util_ROS2_test, args=(image_data, Image, 
                                '/cam0/image_raw', msg_to_dict_fn, assert_data_dict_equal))
        p.start()
        p.join()
        self.assertEqual(p.exitcode, 0, f"Child process failed with exit code {p.exitcode}")

        # ================== Test LiDARData ================== 
        # Create a LiDARData object
        file_path = Path(Path('.'), 'tests', 'files', 'test_RosPublisher', 
                         'test__run_ROS2_publisher_process', 'LiDARData').absolute()
        lidar_data = LiDARData.from_npy_files(file_path, "lidar_link", CoordinateFrame.NED)
        lidar_data.calculate_point_channels(32, -25, 25)

        # Lazily import ROS2 libraries
        PointCloud2 = ModuleImporter.get_module_attribute('sensor_msgs.msg', 'PointCloud2')

        # Write msg_to_dict function
        CvBridge = ModuleImporter.get_module_attribute('cv_bridge', 'CvBridge')
        bridge = CvBridge()
        def msg_to_dict_fn(msg: PointCloud2) -> dict:

            # Map ROS datatype to struct format
            datatype_to_struct = {
                7: 'f',  # FLOAT32
                4: 'I',  # UINT32
                2: 'B',  # UINT8
            }

            # Build struct format for all fields in the message
            struct_endian = '>' if msg.is_bigendian else '<'
            struct_fmt = struct_endian
            for f in msg.fields:
                if f.datatype not in datatype_to_struct:
                    raise NotImplementedError(f"Datatype {f.datatype} for field '{f.name}' not supported")
                struct_fmt += datatype_to_struct[f.datatype]

            # Extract all points
            points = []
            for i in range(0, len(msg.data), msg.point_step):
                values = struct.unpack(struct_fmt, msg.data[i:i+msg.point_step])
                points.append(values)
            points_np = np.array(points, dtype=np.float32)

            # Create a dict mapping field names -> column indices
            field_indices = {f.name: idx for idx, f in enumerate(msg.fields)}

            # Now we can index by name
            xyz = points_np[:, [field_indices['x'], field_indices['y'], field_indices['z']]]
            ring = points_np[:, field_indices['ring']].astype(np.int32)
            time = points_np[:, field_indices['time']]
            intensity = points_np[:, field_indices['intensity']]

            # Return important data in a dictionary
            return {
                "point_clouds": xyz,
                "channels": ring,
                "time": time,
                "intensity": intensity,
                "frame_id": msg.header.frame_id,
                "height": msg.height,
                "width": msg.width,
                "stamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            }
        
        # Write assert_data_dict_equal function
        def assert_data_dict_equal(data_sent: LiDARData, matched_index: int, msg_recieved: dict):
            exp_num_points = data_sent.point_clouds[matched_index].shape[0]
            np.testing.assert_array_equal(data_sent.get_point_cloud_at_index(matched_index)[0], msg_recieved["point_clouds"])
            np.testing.assert_array_equal(data_sent.get_point_cloud_at_index(matched_index)[1], 
                                          msg_recieved["channels"])
            np.testing.assert_array_equal(np.zeros(exp_num_points), msg_recieved["time"])
            np.testing.assert_array_equal(255 * np.ones(exp_num_points), msg_recieved["intensity"])
            np.testing.assert_equal(data_sent.frame_id, msg_recieved["frame_id"])
            np.testing.assert_equal(1, msg_recieved["height"])
            np.testing.assert_equal(exp_num_points, msg_recieved["width"])
            np.testing.assert_almost_equal(float(data_sent.timestamps[matched_index]), msg_recieved["stamp"])
    
        # Test that we can send data over ROS2 and get it back successfully
        p = Process(target=self.util_ROS2_test, args=(lidar_data, PointCloud2, '/points_raw', msg_to_dict_fn, assert_data_dict_equal, True))
        p.start()
        p.join()
        self.assertEqual(p.exitcode, 0, f"Child process failed with exit code {p.exitcode}")

        # ================== Test ImuData ================== 
        # Create a ImuData object
        file_path = Path(Path('.'), 'tests', 'files', os.path.basename(__file__)[:-3], 
                         inspect.currentframe().f_code.co_name, 'ImuData', 'imu.txt').absolute()
        imu_data = ImuData.from_txt(file_path, "base_link", CoordinateFrame.NED, True)

        # Write msg_to_dict_fn
        Imu = ModuleImporter.get_module_attribute('sensor_msgs.msg', 'Imu')
        def msg_to_dict_fn(msg: Imu) -> dict:
            return {
                "linear_acceleration": np.array([msg.linear_acceleration.x,
                                                 msg.linear_acceleration.y,
                                                 msg.linear_acceleration.z]),
                "linear_acceleration_covariance": msg.linear_acceleration_covariance,
                "angular_velocity": np.array([msg.angular_velocity.x,
                                                 msg.angular_velocity.y,
                                                 msg.angular_velocity.z]),
                "angular_velocity_covariance": msg.angular_velocity_covariance,
                "orientation": np.array([msg.orientation.x,
                                         msg.orientation.y,
                                         msg.orientation.z,
                                         msg.orientation.w]),
                "orientation_covariance": msg.orientation_covariance,
                "frame_id": msg.header.frame_id,
                "stamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            }
        
        # Write assert_data_dict_equal function
        def assert_data_dict_equal(data_sent: ImuData, matched_index: int, msg_recieved: dict):
            np.testing.assert_array_equal( data_sent.lin_acc[matched_index].astype(float),             msg_recieved["linear_acceleration"])
            np.testing.assert_array_equal( np.zeros(9),                                                 msg_recieved["linear_acceleration_covariance"])
            np.testing.assert_array_equal( data_sent.ang_vel[matched_index].astype(float),             msg_recieved["angular_velocity"])
            np.testing.assert_array_equal( np.zeros(9),                                                msg_recieved["angular_velocity_covariance"])
            np.testing.assert_array_equal( data_sent.orientations[matched_index].astype(float),        msg_recieved["orientation"])
            np.testing.assert_array_equal( np.zeros(9),                                  msg_recieved["orientation_covariance"])
            np.testing.assert_equal(       data_sent.frame_id,                           msg_recieved["frame_id"])
            np.testing.assert_almost_equal(float(data_sent.timestamps[matched_index]),   msg_recieved["stamp"])
        
        # Test that we can send data over ROS2 and get it back successfully
        p = Process(target=self.util_ROS2_test, args=(imu_data, Imu, '/imu0', msg_to_dict_fn, assert_data_dict_equal, False))
        p.start()
        p.join()
        self.assertEqual(p.exitcode, 0, f"Child process failed with exit code {p.exitcode}")

        # ================== Test OdometryData ================== 
        # Create an OdometryData object
        file_path = Path(Path('.'), 'tests', 'files', 'test_RosPublisher', 'test__run_ROS2_publisher_process', 'OdometryData', 'odomGT.csv').absolute()
        odom_data = OdometryData.from_csv(file_path, "odom", "base_link", CoordinateFrame.FLU, True, None)

        # Write msg_to_dict_fn
        PathMsg = ModuleImporter.get_module_attribute('nav_msgs.msg', 'Path')
        def msg_to_dict_fn(msg: PathMsg) -> dict:
            return {
                "stamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                "frame_id": msg.header.frame_id,
                "position": np.array([msg.poses[-1].pose.position.x,
                                      msg.poses[-1].pose.position.y,
                                      msg.poses[-1].pose.position.z]),
                "orientation": np.array([msg.poses[-1].pose.orientation.x,
                                         msg.poses[-1].pose.orientation.y,
                                         msg.poses[-1].pose.orientation.z,
                                         msg.poses[-1].pose.orientation.w])
            }

        # Write assert_data_dict_equal function
        def assert_data_dict_equal(data_sent: OdometryData, matched_index: int, msg_recieved: dict):
            np.testing.assert_almost_equal(float(data_sent.timestamps[matched_index]), msg_recieved["stamp"])
            np.testing.assert_equal(      data_sent.frame_id,                          msg_recieved["frame_id"])
            i = (matched_index // PATH_SLICE_STEP)
            np.testing.assert_array_equal(data_sent.positions[i * PATH_SLICE_STEP].astype(float),    msg_recieved["position"])
            np.testing.assert_array_equal(data_sent.orientations[i * PATH_SLICE_STEP].astype(float), msg_recieved["orientation"])

        # Test that we can send data over ROS2 and get it back successfully
        p = Process(target=self.util_ROS2_test, args=(odom_data, PathMsg, '/odom_gt', msg_to_dict_fn, assert_data_dict_equal, False, "Path"))
        p.start()
        p.join()
        self.assertEqual(p.exitcode, 0, f"Child process failed with exit code {p.exitcode}")
 
@unittest.skipIf(os.getenv("SKIP_ROS1_TESTS") == "True", "ROS1 not installed")
class TestRosPublisherROS1(unittest.TestCase):

    _roscore_proc = None

    @classmethod
    def setUpClass(cls):
        """Start roscore if it is not already running."""
        # Check if rosmaster is already listening
        try:
            result = subprocess.run(
                ['rostopic', 'list'], capture_output=True, timeout=5)
            if result.returncode == 0:
                return  # roscore already running
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass

        # Start roscore as a new process group so we can clean it up later
        cls._roscore_proc = subprocess.Popen(
            ['roscore'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid,
        )

        # Wait until roscore is ready (rostopic list succeeds)
        deadline = time.time() + 15.0
        while time.time() < deadline:
            try:
                if subprocess.run(['rostopic', 'list'],
                                  capture_output=True, timeout=2).returncode == 0:
                    return
            except (subprocess.TimeoutExpired, FileNotFoundError):
                pass
            time.sleep(0.5)
        raise RuntimeError("roscore did not start within 15 seconds")

    @classmethod
    def tearDownClass(cls):
        """Stop roscore if we started it."""
        if cls._roscore_proc is not None:
            os.killpg(os.getpgid(cls._roscore_proc.pid), signal.SIGTERM)
            cls._roscore_proc.wait(timeout=5)
            cls._roscore_proc = None

    @staticmethod
    def _kill_process_tree(proc: Process):
        """Terminate a multiprocessing.Process and all its descendants."""
        if not proc.is_alive():
            return
        proc.terminate()
        proc.join(timeout=3)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=2)

    def util_ROS1_test(self, data: SequentialData, topic_class: Any, topic_name: str,
                       msg_to_dict_fn: Callable, assert_data_dict_equal: Callable,
                       verbose: bool = False, data_msg_type: Optional[str] = None):

        rospy = ModuleImporter.get_module('rospy')

        # Launch the publisher before we initialize rospy
        p = Process(target=publish_data_ROS_multiprocess, args=([data], [topic_name], [data_msg_type], [500], [1],
                                                                ROSMsgLibType.ROSPY, False, verbose, 0.0, True))
        p.start()

        # Initialize ROS1 node for subscribing
        rospy.init_node('test_listener', anonymous=True)

        # Store received messages
        received = []

        def callback(msg):
            received.append(msg_to_dict_fn(msg))
            rospy.loginfo(f"Received msg {len(received)-1} at time {received[-1]['stamp']}")

        # Create subscriber
        rospy.Subscriber(topic_name, topic_class, callback)

        # Spin and wait for messages
        try:
            start_time = time.time()
            timeout_sec = 5.0
            rate = rospy.Rate(10)  # 10 Hz
            while not rospy.is_shutdown() and (time.time() - start_time) < timeout_sec:
                rate.sleep()

            # Make sure we received at least one message
            self.assertTrue(len(received) > 0, "No messages received!")

            # Make sure data is correct for each message we received
            data_ts_floats = data.timestamps.astype(float)
            for j in range(len(received)):
                stamp = received[j]['stamp']
                matches = np.where(np.isclose(data_ts_floats, stamp, atol=1e-6))[0]
                if matches.size > 0:
                    matched_index = int(matches[0])
                    assert_data_dict_equal(data, matched_index, received[j])
                else:
                    self.fail("Received ROS Message has a timestamp that doesn't match any of the sent messages!")

        finally:
            rospy.signal_shutdown("Test complete")
            p.join(timeout=5)
            if p.is_alive():
                self._kill_process_tree(p)

    def test__run_ROS1_publisher_process(self):
        """ Test that we can publish to ROS1 without losing data. """

        # ================== Test ImageData ==================
        file_path = Path(Path('.'), 'tests', 'files', 'test_RosPublisher',
                         'test__run_ROS2_publisher_process', 'ImageData').absolute()
        image_data = ImageDataInMemory.from_image_files(file_path, '/cam0')

        Image = ModuleImporter.get_module_attribute('sensor_msgs.msg', 'Image')
        CvBridge = ModuleImporter.get_module_attribute('cv_bridge', 'CvBridge')
        bridge = CvBridge()

        def img_msg_to_dict_fn(msg: Image) -> dict:
            image: NDArray = bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            return {
                "image": image,
                "height": msg.height,
                "width": msg.width,
                "encoding": msg.encoding,
                "frame_id": msg.header.frame_id,
                "stamp": msg.header.stamp.secs + msg.header.stamp.nsecs * 1e-9
            }

        def img_assert_data_dict_equal(data_sent: ImageData, matched_index: int, msg_received: dict):
            np.testing.assert_array_equal(data_sent.images[matched_index], msg_received["image"])
            np.testing.assert_equal(data_sent.height, msg_received["height"])
            np.testing.assert_equal(data_sent.width, msg_received["width"])
            np.testing.assert_equal(data_sent.encoding, ImageData.ImageEncoding.from_ros2_str(msg_received["encoding"]))
            np.testing.assert_equal(data_sent.frame_id, msg_received["frame_id"])
            np.testing.assert_almost_equal(float(data_sent.timestamps[matched_index]), msg_received["stamp"])

        p = Process(target=self.util_ROS1_test, args=(image_data, Image,
                                                       '/cam0/image_raw', img_msg_to_dict_fn, img_assert_data_dict_equal))
        p.start()
        p.join(timeout=ROS1_SUBTEST_TIMEOUT)
        if p.is_alive():
            self._kill_process_tree(p)
            self.fail(f"ImageData sub-test timed out after {ROS1_SUBTEST_TIMEOUT}s")
        self.assertEqual(p.exitcode, 0, f"Child process failed with exit code {p.exitcode}")

        # ================== Test ImuData ==================
        file_path = Path(Path('.'), 'tests', 'files', 'test_RosPublisher',
                         'test__run_ROS2_publisher_process', 'ImuData', 'imu.txt').absolute()
        imu_data = ImuData.from_txt(file_path, "base_link", CoordinateFrame.NED, True)

        Imu = ModuleImporter.get_module_attribute('sensor_msgs.msg', 'Imu')

        def imu_msg_to_dict_fn(msg: Imu) -> dict:
            return {
                "linear_acceleration": np.array([msg.linear_acceleration.x,
                                                 msg.linear_acceleration.y,
                                                 msg.linear_acceleration.z]),
                "linear_acceleration_covariance": list(msg.linear_acceleration_covariance),
                "angular_velocity": np.array([msg.angular_velocity.x,
                                              msg.angular_velocity.y,
                                              msg.angular_velocity.z]),
                "angular_velocity_covariance": list(msg.angular_velocity_covariance),
                "orientation": np.array([msg.orientation.x,
                                         msg.orientation.y,
                                         msg.orientation.z,
                                         msg.orientation.w]),
                "orientation_covariance": list(msg.orientation_covariance),
                "frame_id": msg.header.frame_id,
                "stamp": msg.header.stamp.secs + msg.header.stamp.nsecs * 1e-9
            }

        def imu_assert_data_dict_equal(data_sent: ImuData, matched_index: int, msg_received: dict):
            np.testing.assert_array_equal(data_sent.lin_acc[matched_index].astype(float), msg_received["linear_acceleration"])
            np.testing.assert_array_equal(np.zeros(9), msg_received["linear_acceleration_covariance"])
            np.testing.assert_array_equal(data_sent.ang_vel[matched_index].astype(float), msg_received["angular_velocity"])
            np.testing.assert_array_equal(np.zeros(9), msg_received["angular_velocity_covariance"])
            np.testing.assert_array_equal(data_sent.orientations[matched_index].astype(float), msg_received["orientation"])
            np.testing.assert_array_equal(np.zeros(9), msg_received["orientation_covariance"])
            np.testing.assert_equal(data_sent.frame_id, msg_received["frame_id"])
            np.testing.assert_almost_equal(float(data_sent.timestamps[matched_index]), msg_received["stamp"])

        p = Process(target=self.util_ROS1_test, args=(imu_data, Imu, '/imu0', imu_msg_to_dict_fn, imu_assert_data_dict_equal, False))
        p.start()
        p.join(timeout=ROS1_SUBTEST_TIMEOUT)
        if p.is_alive():
            self._kill_process_tree(p)
            self.fail(f"ImuData sub-test timed out after {ROS1_SUBTEST_TIMEOUT}s")
        self.assertEqual(p.exitcode, 0, f"Child process failed with exit code {p.exitcode}")


class _Stream(SequentialData):
    """ A sensor stream reduced to what publish_dataset_ROS reads: timestamps and an inclusive crop. """

    def crop_data(self, start: Decimal, end: Decimal):
        self.timestamps = self.timestamps[(self.timestamps >= start) & (self.timestamps <= end)]
        self._invalidate_cache()


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestPublishDatasetROS(unittest.TestCase):

    def setUp(self):
        """ A fake loader whose robots stream at distinct rates, so a swapped stream or rate shows. """
        self.loaded: dict = {}
        self.calibrations: dict = {}
        self.load_calls: list = []
        self.calibration_calls: list = []
        test = self

        def stream(name: str, start: str, hz: int, n: int) -> _Stream:
            return _Stream(name, [Decimal(start) + Decimal(i) / Decimal(hz) for i in range(n)])

        class FakeLoader:
            @staticmethod
            def load_sensor_streams(dataset_path: str, robot: str, use_lidar: bool, use_gt_odom: bool, **kwargs):
                test.load_calls.append((dataset_path, robot, use_lidar, use_gt_odom, kwargs))
                streams = (stream('rgb', '100.0', 10, 21), None if use_lidar else stream('depth', '100.2', 5, 10),
                           stream('lidar', '100.1', 4, 8) if use_lidar else None, stream('odom', '99.9', 20, 41))
                test.loaded[robot] = streams
                return streams

            @staticmethod
            def get_calibration(dataset_path: str, robot: str, **kwargs):
                test.calibration_calls.append((dataset_path, robot, kwargs))
                camera = CameraData(f'{robot}_cam', 640, 480, CameraData.DistortionModel.RADIAL_TANGENTIAL,
                                    CameraData.CameraModel.PINHOLE, 0.0, np.eye(3), np.zeros(5), np.eye(3),
                                    np.zeros((3, 4)))
                test.calibrations[robot] = camera
                return SimpleNamespace(get_cam_params=lambda which: camera if which == CameraType.RGB else None)

        loader_patch = mock.patch.object(DataLoaderSLAM, 'loader_for', side_effect=lambda name: FakeLoader)
        self.loader_for = loader_patch.start()
        self.addCleanup(loader_patch.stop)
        publish_patch = mock.patch.object(RosPublisherModule, 'publish_data_ROS_multiprocess')
        self.publish = publish_patch.start()
        self.addCleanup(publish_patch.stop)

    def _published(self) -> dict:
        """ The one publish_data_ROS_multiprocess call's keyword arguments. """
        self.publish.assert_called_once()
        self.assertEqual(self.publish.call_args.args, ())
        return self.publish.call_args.kwargs

    def test_two_robots_with_depth(self):
        """ Each robot's rgb, depth, odom and camera_info, in that order, with their rates, workers and types. """
        publish_dataset_ROS('hercules', '/data/V1', ['A', 'B'], workers=3)
        self.loader_for.assert_called_once_with('hercules')
        kwargs = self._published()
        self.assertEqual(kwargs['data_topics'], ['/A/rgb', '/A/depth', '/A/odom', '/A/camera_info',
                                                 '/B/rgb', '/B/depth', '/B/odom', '/B/camera_info'])
        for robot, offset in (('A', 0), ('B', 4)):
            rgb, depth, _, odom = self.loaded[robot]
            self.assertIs(kwargs['data_list'][offset], rgb)
            self.assertIs(kwargs['data_list'][offset + 1], depth)
            self.assertIs(kwargs['data_list'][offset + 2], odom)
        np.testing.assert_allclose(kwargs['data_hz'], [10.0, 5.0, 20.0, 1.0] * 2)
        self.assertEqual(kwargs['data_workers'], [3, 3, 1, 1] * 2)
        self.assertEqual(kwargs['data_msg_type'], [None, None, 'Odometry', None] * 2)
        self.assertEqual(kwargs['libtype'], ROSMsgLibType.RCLPY)
        self.assertEqual((kwargs['shutdown_ros'], kwargs['wait_for_sub'], kwargs['publish_clock']), (False, True, False))
        self.assertEqual([call[1] for call in self.load_calls], ['A', 'B'])
        self.assertEqual([call[1] for call in self.calibration_calls], ['A', 'B'])

    def test_camera_info_is_a_stamped_copy_of_the_rgb_calibration(self):
        """ camera_info is the RGB camera's calibration, stamped at the robot's first sensor stamp; the loader's is untouched. """
        publish_dataset_ROS('hercules', '/data/V1', ['A'])
        camera_info: CameraData = self._published()['data_list'][3]
        original: CameraData = self.calibrations['A']
        self.assertIsNot(camera_info, original)
        self.assertEqual((camera_info.frame_id, camera_info.width, camera_info.height), ('A_cam', 640, 480))
        np.testing.assert_array_equal(camera_info.K, original.K)
        self.assertEqual(list(camera_info.timestamps), [Decimal('99.9')])
        self.assertEqual(list(original.timestamps), [Decimal('0')])

    def test_lidar_streams_replace_depth(self):
        """ With use_lidar the robot's lidar stream is published on its lidar topic instead of depth. """
        publish_dataset_ROS('hercules', '/data/V1', ['A'], use_lidar=True)
        kwargs = self._published()
        self.assertEqual(kwargs['data_topics'], ['/A/rgb', '/A/lidar', '/A/odom', '/A/camera_info'])
        self.assertIs(kwargs['data_list'][1], self.loaded['A'][2])
        np.testing.assert_allclose(kwargs['data_hz'], [10.0, 4.0, 20.0, 1.0])

    def test_topic_template(self):
        """ Topic names come from the template's robot and stream fields. """
        publish_dataset_ROS('hercules', '/data/V1', ['A'], topic_template='/{robot}/sensors/{stream}')
        self.assertEqual(self._published()['data_topics'],
                         ['/A/sensors/rgb', '/A/sensors/depth', '/A/sensors/odom', '/A/sensors/camera_info'])

    def test_loader_arguments_reach_every_robot(self):
        """ use_lidar, use_gt_odom and extra loader arguments reach both the streams and the calibration. """
        publish_dataset_ROS('kimera_multi', '/data/V2', ['A', 'B'], use_lidar=True, use_gt_odom=True, sequence='s1')
        self.assertEqual(self.load_calls, [('/data/V2', 'A', True, True, {'sequence': 's1'}),
                                           ('/data/V2', 'B', True, True, {'sequence': 's1'})])
        self.assertEqual(self.calibration_calls, [('/data/V2', 'A', {'sequence': 's1'}), ('/data/V2', 'B', {'sequence': 's1'})])

    def test_duration_crops_from_the_robots_earliest_stamp(self):
        """ Every stream keeps [earliest first stamp, + duration], measured from odom's 99.9, not each stream's own start. """
        publish_dataset_ROS('hercules', '/data/V1', ['A'], duration=0.5)
        rgb, depth, _, odom = self.loaded['A']
        self.assertEqual(list(rgb.timestamps), [Decimal('100.0') + Decimal(i) / 10 for i in range(5)])
        self.assertEqual(list(depth.timestamps), [Decimal('100.2'), Decimal('100.4')])
        self.assertEqual(list(odom.timestamps), [Decimal('99.9') + Decimal(i) / 20 for i in range(11)])

    def test_no_duration_keeps_every_sample(self):
        """ Without a duration nothing is cropped. """
        publish_dataset_ROS('hercules', '/data/V1', ['A'])
        self.assertEqual([s.len() for s in self.loaded['A'] if s is not None], [21, 10, 41])

    def test_non_positive_duration_raises(self):
        """ A duration of zero or less would publish nothing, so it is refused before loading. """
        for duration in (0.0, -1.0):
            with self.subTest(duration=duration):
                with self.assertRaisesRegex(ValueError, 'duration'):
                    publish_dataset_ROS('hercules', '/data/V1', ['A'], duration=duration)
        self.assertEqual(self.load_calls, [])
        self.publish.assert_not_called()

    def test_stream_with_fewer_than_two_samples_raises(self):
        """ Cropped to [99.9, 100.0], rgb keeps one sample and so has no rate; it is refused rather than given a guess. """
        with self.assertRaisesRegex(ValueError, 'Not enough data samples'):
            publish_dataset_ROS('hercules', '/data/V1', ['A'], duration=0.1)
        self.publish.assert_not_called()


if __name__ == "__main__":
    unittest.main()