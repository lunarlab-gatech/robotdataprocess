from contextlib import redirect_stdout
from decimal import Decimal
import io
import numpy as np
import os
from pathlib import Path
import pickle
from robotdataprocess.data_types.Data import ROSMsgLibType
from robotdataprocess.data_types.SequentialData.SequentialData import SequentialData
import robotdataprocess.ros.Ros2BagWrapper as Ros2BagWrapperModule
from robotdataprocess.ros.Ros2BagWrapper import Ros2BagWrapper
import rosbags.interfaces
from rosbags.rosbag1 import Reader as Reader1
from rosbags.rosbag2 import Reader as Reader2
from rosbags.typesys import get_types_from_msg, get_typestore, Stores
from rosbags.typesys.store import Typestore
import tempfile
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
import unittest
from unittest.mock import patch
import yaml

NO_EXTERNAL_MSGS = "No `external_msgs_path` path provided, using no external msgs for ros2 Typestore\n"
POSE_STAMPED_KEYS = ['header.frame_id', 'header.stamp.sec', 'header.stamp.nanosec', 'pose.position.x',
                     'pose.position.y', 'pose.position.z', 'pose.orientation.x', 'pose.orientation.y',
                     'pose.orientation.z', 'pose.orientation.w']
TRANSFORM_STAMPED_KEYS = ['child_frame_id', 'header.frame_id', 'header.stamp.sec', 'header.stamp.nanosec',
                          'transform.translation.x', 'transform.translation.y', 'transform.translation.z',
                          'transform.rotation.x', 'transform.rotation.y', 'transform.rotation.z',
                          'transform.rotation.w']
FLAT_MAPPING_KEYS = {
    "builtin_interfaces/msg/Time": ['sec', 'nanosec'],
    "geometry_msgs/msg/Point": ['x', 'y', 'z'],
    "geometry_msgs/msg/Pose": ['position.x', 'position.y', 'position.z', 'orientation.x', 'orientation.y',
                               'orientation.z', 'orientation.w'],
    "geometry_msgs/msg/PoseStamped": POSE_STAMPED_KEYS,
    "geometry_msgs/msg/PoseWithCovariance": ['covariance', 'pose.position.x', 'pose.position.y', 'pose.position.z',
                                             'pose.orientation.x', 'pose.orientation.y', 'pose.orientation.z',
                                             'pose.orientation.w'],
    "geometry_msgs/msg/Quaternion": ['x', 'y', 'z', 'w'],
    "geometry_msgs/msg/Transform": ['translation.x', 'translation.y', 'translation.z', 'rotation.x', 'rotation.y',
                                    'rotation.z', 'rotation.w'],
    "geometry_msgs/msg/TransformStamped": TRANSFORM_STAMPED_KEYS,
    "geometry_msgs/msg/Twist": ['linear.x', 'linear.y', 'linear.z', 'angular.x', 'angular.y', 'angular.z'],
    "geometry_msgs/msg/TwistWithCovariance": ['covariance', 'twist.linear.x', 'twist.linear.y', 'twist.linear.z',
                                              'twist.angular.x', 'twist.angular.y', 'twist.angular.z'],
    "geometry_msgs/msg/Vector3": ['x', 'y', 'z'],
    "nav_msgs/msg/Odometry": ['child_frame_id', 'header.frame_id', 'header.stamp.sec', 'header.stamp.nanosec',
                              'pose.covariance', 'pose.pose.position.x', 'pose.pose.position.y',
                              'pose.pose.position.z', 'pose.pose.orientation.x', 'pose.pose.orientation.y',
                              'pose.pose.orientation.z', 'pose.pose.orientation.w', 'twist.covariance',
                              'twist.twist.linear.x', 'twist.twist.linear.y', 'twist.twist.linear.z',
                              'twist.twist.angular.x', 'twist.twist.angular.y', 'twist.twist.angular.z'],
    "nav_msgs/msg/Path": ['header.frame_id', 'header.stamp.sec', 'header.stamp.nanosec']
                         + ['poses.' + k for k in POSE_STAMPED_KEYS],
    "rosgraph_msgs/msg/Clock": ['clock.sec', 'clock.nanosec'],
    "sensor_msgs/msg/Image": ['height', 'width', 'encoding', 'is_bigendian', 'step', 'data', 'header.frame_id',
                              'header.stamp.sec', 'header.stamp.nanosec'],
    "sensor_msgs/msg/Imu": ['orientation_covariance', 'angular_velocity_covariance', 'linear_acceleration_covariance',
                            'header.frame_id', 'header.stamp.sec', 'header.stamp.nanosec', 'orientation.x',
                            'orientation.y', 'orientation.z', 'orientation.w', 'angular_velocity.x',
                            'angular_velocity.y', 'angular_velocity.z', 'linear_acceleration.x',
                            'linear_acceleration.y', 'linear_acceleration.z'],
    "sensor_msgs/msg/CameraInfo": ['height', 'width', 'distortion_model', 'd', 'k', 'r', 'p', 'binning_x',
                                   'binning_y', 'header.frame_id', 'header.stamp.sec', 'header.stamp.nanosec',
                                   'roi.x_offset', 'roi.y_offset', 'roi.height', 'roi.width', 'roi.do_rectify'],
    "sensor_msgs/msg/PointCloud2": ['height', 'width', 'is_bigendian', 'point_step', 'row_step', 'data', 'is_dense',
                                    'header.frame_id', 'header.stamp.sec', 'header.stamp.nanosec', 'fields.name',
                                    'fields.offset', 'fields.datatype', 'fields.count'],
    "sensor_msgs/msg/PointField": ['name', 'offset', 'datatype', 'count'],
    "sensor_msgs/msg/RegionOfInterest": ['x_offset', 'y_offset', 'height', 'width', 'do_rectify'],
    "std_msgs/msg/Header": ['frame_id', 'stamp.sec', 'stamp.nanosec'],
    "tf2_msgs/msg/TFMessage": ['transforms.' + k for k in TRANSFORM_STAMPED_KEYS],
}


class _StampedPoseData(SequentialData):
    """Minimal SequentialData whose ROS messages are rosbags PoseStamped/PointStamped built from its stamps."""

    def __init__(self, frame_id: str, timestamps: list):
        super().__init__(frame_id, timestamps)
        self.type_calls: List[tuple] = []

    def get_ros_msg_type(self, lib_type: ROSMsgLibType, *msg_type: str) -> str:
        """Records the call; 'Point' selects PointStamped, otherwise PoseStamped."""
        self.type_calls.append((lib_type,) + msg_type)
        if msg_type == ('Point',):
            return 'geometry_msgs/msg/PointStamped'
        return 'geometry_msgs/msg/PoseStamped'

    def get_ros_msg(self, lib_type: ROSMsgLibType, i: int, *msg_type: str) -> Any:
        """Builds message ``i`` with x = i + 0.5 and the header stamp from ``timestamps[i]``."""
        types = get_typestore(Stores.ROS2_HUMBLE).types
        stamp = self.timestamps[i]
        sec = int(stamp)
        nanosec = int((stamp - sec) * Decimal('1e9'))
        header = types['std_msgs/msg/Header'](stamp=types['builtin_interfaces/msg/Time'](sec=sec, nanosec=nanosec),
                                              frame_id=self.frame_id)
        point = types['geometry_msgs/msg/Point'](x=i + 0.5, y=-1.0, z=2.0)
        if msg_type == ('Point',):
            return types['geometry_msgs/msg/PointStamped'](header=header, point=point)
        quat = types['geometry_msgs/msg/Quaternion'](x=0.0, y=0.0, z=0.0, w=1.0)
        return types['geometry_msgs/msg/PoseStamped'](header=header, pose=types['geometry_msgs/msg/Pose'](
            position=point, orientation=quat))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestRos2BagWrapperLock(unittest.TestCase):
    """Locks Ros2BagWrapper behaviour on small bags generated in temporary directories."""

    # rosbags >= 0.10 parses QoS profiles into Qos objects; older versions (Python < 3.10) keep rosbag2's YAML string
    qos_objects: bool = hasattr(rosbags.interfaces, 'Qos')

    # rosbag2 durability codes
    durability_system_default: int = 0
    durability_transient_local: int = 1
    durability_volatile: int = 2

    def setUp(self):
        self.tmp: tempfile.TemporaryDirectory = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root: Path = Path(self.tmp.name)
        self.ts2: Typestore = get_typestore(Stores.ROS2_HUMBLE)
        self.ts1: Typestore = get_typestore(Stores.ROS1_NOETIC)

    # ============================== Helpers ==============================

    def _qos(self, durability: int) -> Any:
        """A QoS profile that differs only in durability, as a Qos object or a rosbag2 YAML entry dict."""
        if not self.qos_objects:
            zero_yaml: Dict[str, int] = {'sec': 0, 'nsec': 0}
            return {'history': 1, 'depth': 1, 'reliability': 1, 'durability': durability, 'deadline': zero_yaml,
                    'lifespan': zero_yaml, 'liveliness': 1, 'liveliness_lease_duration': zero_yaml,
                    'avoid_ros_namespace_conventions': False}
        interfaces = rosbags.interfaces
        zero = interfaces.QosTime(sec=0, nsec=0)
        return interfaces.Qos(history=interfaces.QosHistory.KEEP_LAST, depth=1,
                              reliability=interfaces.QosReliability.RELIABLE,
                              durability=interfaces.QosDurability(durability), deadline=zero, lifespan=zero,
                              liveliness=interfaces.QosLiveliness.AUTOMATIC, liveliness_lease_duration=zero,
                              avoid_ros_namespace_conventions=False)

    def _profiles(self, qos: List[Any]) -> Any:
        """A connection's offered_qos_profiles in the installed rosbags' form: a list, or a YAML string."""
        if self.qos_objects:
            return qos
        if len(qos) == 0:
            return ''
        return yaml.safe_dump(qos)

    def _string(self, text: str) -> Any:
        """A ROS2 std_msgs/String message."""
        return self.ts2.types['std_msgs/msg/String'](data=text)

    def _header(self, sec: int, nanosec: int, frame_id: str) -> Any:
        """A ROS2 std_msgs/Header message."""
        types = self.ts2.types
        return types['std_msgs/msg/Header'](stamp=types['builtin_interfaces/msg/Time'](sec=sec, nanosec=nanosec),
                                            frame_id=frame_id)

    def _pose_stamped(self, sec: int, frame_id: str, xyz: Tuple[float, float, float],
                      quat: Tuple[float, float, float, float]) -> Any:
        """A ROS2 PoseStamped message."""
        types = self.ts2.types
        pose = types['geometry_msgs/msg/Pose'](position=types['geometry_msgs/msg/Point'](x=xyz[0], y=xyz[1], z=xyz[2]),
                                               orientation=types['geometry_msgs/msg/Quaternion'](
                                                   x=quat[0], y=quat[1], z=quat[2], w=quat[3]))
        return types['geometry_msgs/msg/PoseStamped'](header=self._header(sec, 7, frame_id), pose=pose)

    def _write_bag(self, name: str, topics: List[Tuple[str, str, List[Any], List[Tuple[int, Any]]]]) -> Path:
        """Writes a ROS2 bag with (topic, msgtype, qos_profiles, [(write_ns, msg)]) entries; returns its path."""
        bag_path = self.root / name
        writer = Ros2BagWrapper._create_writer2(bag_path)
        writer.open()
        for topic, msgtype, qos, messages in topics:
            conn = writer.add_connection(topic, msgtype, typestore=self.ts2, offered_qos_profiles=self._profiles(qos))
            for write_ns, msg in messages:
                writer.write(conn, write_ns, self.ts2.serialize_cdr(msg, msgtype))
        writer.close()
        return bag_path

    def _string_bag(self, name: str, counts: Dict[str, int]) -> Path:
        """Bag with one std_msgs/String topic per entry; message j of a topic is written at (j+1)*100 + k ns."""
        topics = []
        k = 0
        for topic, count in counts.items():
            messages = []
            for j in range(count):
                messages.append(((j + 1) * 100 + k, self._string(f"{topic}:{j}")))
            topics.append((topic, 'std_msgs/msg/String', [self._qos(self.durability_volatile)], messages))
            k += 1
        return self._write_bag(name, topics)

    def _read_ros2(self, bag_path: Path) -> Dict[str, List[Tuple[int, Any]]]:
        """Reads every message of a ROS2 bag as {topic: [(write_ns, msg)]}."""
        out: Dict[str, List[Tuple[int, Any]]] = {}
        with Reader2(bag_path) as reader:
            for conn in reader.connections:
                out[conn.topic] = []
            for conn, timestamp, rawdata in reader.messages():
                out[conn.topic].append((timestamp, self.ts2.deserialize_cdr(rawdata, conn.msgtype)))
        return out

    @staticmethod
    def _bare_wrapper() -> Ros2BagWrapper:
        """Wrapper without a bag (bypasses __init__) with an empty ROS1 typestore cache."""
        wrapper = object.__new__(Ros2BagWrapper)
        wrapper.typestore1 = get_typestore(Stores.ROS1_NOETIC)
        wrapper.ros1_msg_instances = {}
        return wrapper

    # ============================== Construction ==============================

    def test_init_accepts_str_and_path_and_loads_metadata(self):
        """str and Path arguments both become Paths; metadata.yaml is parsed; get_typestore returns it."""
        bag = self._string_bag('bag', {'/a': 2})
        msgs_dir = self.root / 'ext'
        (msgs_dir / 'my_pkg' / 'msg').mkdir(parents=True)
        (msgs_dir / 'my_pkg' / 'msg' / 'Foo.msg').write_text('int32 a\nstring b\n', encoding='utf-8')
        (msgs_dir / 'other_pkg' / 'types').mkdir(parents=True)
        (msgs_dir / 'other_pkg' / 'types' / 'Bar.msg').write_text('float64 c\n', encoding='utf-8')

        wrapper = Ros2BagWrapper(str(bag), str(msgs_dir))
        self.assertEqual(wrapper.bag_path, bag)
        self.assertIsInstance(wrapper.bag_path, Path)
        self.assertEqual(wrapper.external_msgs_path, msgs_dir)
        self.assertIsInstance(wrapper.external_msgs_path, Path)
        self.assertIs(wrapper.get_typestore(), wrapper.typestore2)
        self.assertIn('my_pkg/msg/Foo', wrapper.typestore2.types)
        self.assertIn('other_pkg/types/msg/Bar', wrapper.typestore2.types)
        self.assertEqual(wrapper.metadata['rosbag2_bagfile_information']['message_count'], 2)

        out = io.StringIO()
        with redirect_stdout(out):
            wrapper = Ros2BagWrapper(bag, None)
        self.assertEqual(out.getvalue(), NO_EXTERNAL_MSGS)
        self.assertIs(wrapper.bag_path, bag)
        self.assertIsNone(wrapper.external_msgs_path)
        self.assertNotIn('my_pkg/msg/Foo', wrapper.typestore2.types)
        self.assertIn('sensor_msgs/msg/Imu', wrapper.typestore2.types)

        with redirect_stdout(io.StringIO()):
            wrapper = Ros2BagWrapper(bag, msgs_dir)
        self.assertIs(wrapper.external_msgs_path, msgs_dir)

    def test_init_missing_metadata_raises(self):
        """A directory without metadata.yaml raises FileNotFoundError naming the expected path."""
        empty = self.root / 'empty'
        empty.mkdir()
        with redirect_stdout(io.StringIO()), self.assertRaises(FileNotFoundError) as ctx:
            Ros2BagWrapper(empty, None)
        self.assertEqual(str(ctx.exception), f"Unable to find metadata.yaml in ROS2 bag: {empty / 'metadata.yaml'}")

    def test_guess_msgtype(self):
        """The type name is the last three path parts, with 'msg' inserted when absent."""
        self.assertEqual(Ros2BagWrapper._guess_msgtype(Path('/x/y/pkg/msg/Foo.msg')), 'pkg/msg/Foo')
        self.assertEqual(Ros2BagWrapper._guess_msgtype(Path('/x/y/pkg/sub/Foo.msg')), 'pkg/sub/msg/Foo')

    def test_invalid_external_msg_is_silently_ignored(self):
        """Any error while registering external msgs prints the 'no external msgs' notice."""
        msgs_dir = self.root / 'bad_ext'
        (msgs_dir / 'bad_pkg' / 'msg').mkdir(parents=True)
        (msgs_dir / 'bad_pkg' / 'msg' / 'Broken.msg').write_text('not_a_type !!\n', encoding='utf-8')
        out = io.StringIO()
        with redirect_stdout(out):
            typestore = Ros2BagWrapper._create_typestore_with_external_msgs(Stores.ROS2_HUMBLE, msgs_dir)
        # NOTE: locks current behaviour; suspected bug: bare except hides real parse errors behind a misleading notice
        self.assertEqual(out.getvalue(), NO_EXTERNAL_MSGS)
        self.assertNotIn('bad_pkg/msg/Broken', typestore.types)

    def test_create_writer2_version_compatibility(self):
        """Writers supporting 'version' get version=9; older ones are built with the path only."""
        calls: List[tuple] = []

        class NewWriter:
            def __init__(self, path: Any, version: Optional[int] = None):
                calls.append(('new', path, version))

        class OldWriter:
            def __init__(self, path: Any):
                calls.append(('old', path))

        with patch.object(Ros2BagWrapperModule, 'Writer2', NewWriter):
            self.assertIsInstance(Ros2BagWrapper._create_writer2('/p'), NewWriter)
        with patch.object(Ros2BagWrapperModule, 'Writer2', OldWriter):
            self.assertIsInstance(Ros2BagWrapper._create_writer2(Path('/q')), OldWriter)
        self.assertEqual(calls, [('new', '/p', 9), ('old', Path('/q'))])

    # ============================== Metadata / utilities ==============================

    def test_get_topic_count(self):
        """Counts come from metadata.yaml; unknown topics raise ValueError."""
        bag = self._string_bag('bag', {'/a': 3, '/b': 1})
        with redirect_stdout(io.StringIO()):
            wrapper = Ros2BagWrapper(bag, None)
        self.assertEqual(wrapper.get_topic_count('/a'), 3)
        self.assertEqual(wrapper.get_topic_count('/b'), 1)
        with self.assertRaisesRegex(ValueError, "^Topic '/c' doesn't exist in the current bag!$"):
            wrapper.get_topic_count('/c')

    def test_get_time_span(self):
        """The span runs from metadata.yaml's starting time for its duration, exact to the nanosecond."""
        bag: Path = self.root / 'span_bag'
        bag.mkdir()
        (bag / 'metadata.yaml').write_text(
            "rosbag2_bagfile_information:\n"
            "  starting_time: {nanoseconds_since_epoch: 1797284917722989897}\n"
            "  duration: {nanoseconds: 400969012345}\n")
        with redirect_stdout(io.StringIO()):
            wrapper = Ros2BagWrapper(bag, None)
        self.assertEqual(wrapper.get_time_span(),
                         (Decimal('1797284917.722989897'), Decimal('1797285318.692002242')))

    def test_extract_timestamp(self):
        """Header stamps become exact nanosecond Decimals; header-less messages raise ValueError."""
        msg = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=12, nanosec=5)))
        self.assertEqual(Ros2BagWrapper.extract_timestamp(msg), Decimal('12.000000005'))
        msg = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=999999999)))
        self.assertEqual(Ros2BagWrapper.extract_timestamp(msg), Decimal('0.999999999'))
        with self.assertRaisesRegex(ValueError, '^Messages does not have a valid header with timestamp: '):
            Ros2BagWrapper.extract_timestamp(SimpleNamespace(data=1))
        with self.assertRaisesRegex(ValueError, '^Messages does not have a valid header with timestamp: '):
            Ros2BagWrapper.extract_timestamp(SimpleNamespace(header=SimpleNamespace(frame_id='f')))

    # ============================== Downsampling ==============================

    def test_downsample_keeps_linspace_indices(self):
        """Kept indices are linspace(0, n-1, round(n*ratio)) with half-even rounding; others are pruned."""
        bag = self._string_bag('bag', {'/a': 7, '/b': 7, '/c': 3, '/e': 5, '/d': 4, '/f': 8})
        with redirect_stdout(io.StringIO()):
            wrapper = Ros2BagWrapper(bag, None)
            out_bag = self.root / 'down'
            wrapper.downsample(str(out_bag), {'/a': 0.5, '/b': 0.3, '/c': 1.0, '/e': 0.5, '/f': 0.5, '/missing': 1.0})
        result = self._read_ros2(out_bag)
        self.assertEqual(sorted(result.keys()), ['/a', '/b', '/c', '/e', '/f'])
        kept: Dict[str, List[str]] = {}
        for topic, messages in result.items():
            kept[topic] = [m.data for _, m in messages]
        self.assertEqual(kept['/a'], ['/a:0', '/a:2', '/a:4', '/a:6'])
        self.assertEqual(kept['/b'], ['/b:0', '/b:6'])
        self.assertEqual(kept['/c'], ['/c:0', '/c:1', '/c:2'])
        self.assertEqual(kept['/e'], ['/e:0', '/e:4'])

        # linspace(0, 7, 4) = [0, 2.33, 4.67, 7] is truncated, not rounded
        self.assertEqual(kept['/f'], ['/f:0', '/f:2', '/f:4', '/f:7'])
        self.assertEqual([t for t, _ in result['/a']], [100, 300, 500, 700])
        with Reader2(out_bag) as reader:
            for conn in reader.connections:
                self.assertEqual(conn.ext.offered_qos_profiles, self._profiles([self._qos(self.durability_volatile)]))

    def test_downsample_errors(self):
        """Existing outputs and out-of-range ratios raise (in that order); there is no unmentioned-topic mode."""
        bag = self._string_bag('bag', {'/a': 2})
        with redirect_stdout(io.StringIO()):
            wrapper = Ros2BagWrapper(bag, None)
        existing = self.root / 'exists'
        existing.mkdir()
        with self.assertRaises(TypeError):
            wrapper.downsample(existing, {'/a': 2.0}, True)
        with self.assertRaisesRegex(AssertionError, '^Delete Output Directory first!$'):
            wrapper.downsample(existing, {'/a': 2.0})
        for bad_ratio in [0, 0.0, -0.5, 1.0000001, 2]:
            with self.assertRaisesRegex(ValueError, r'^Downsample rates must be >0 and <= 1$'):
                wrapper.downsample(self.root / 'never', {'/a': 1.0, '/b': bad_ratio})
        self.assertFalse((self.root / 'never').exists())

    # ============================== Cropping ==============================

    def test_crop_keeps_half_open_window(self):
        """Crop keeps messages with write time in [start, end) and copies every connection."""
        types = self.ts2.types
        clock_type = types['rosgraph_msgs/msg/Clock']
        time_type = types['builtin_interfaces/msg/Time']
        clock_msgs = []
        for i, write_ns in enumerate([1_000_000_000, 1_500_000_000, 2_000_000_000, 2_500_000_000]):
            clock_msgs.append((write_ns, clock_type(clock=time_type(sec=i, nanosec=i))))
        latched = self._qos(self.durability_transient_local)
        bag = self._write_bag('bag', [('/clock', 'rosgraph_msgs/msg/Clock', [latched], clock_msgs),
                                      ('/late', 'std_msgs/msg/String', [], [(3_000_000_000, self._string('x'))]),
                                      ('/edge', 'std_msgs/msg/String', [], [(1_499_999_999, self._string('y'))])])
        with redirect_stdout(io.StringIO()):
            wrapper = Ros2BagWrapper(bag, None)
        out_bag = self.root / 'crop'
        self.assertIsNone(wrapper.crop(out_bag, 1.5, 2.5))
        result = self._read_ros2(out_bag)
        self.assertEqual(sorted(result.keys()), ['/clock', '/edge', '/late'])
        self.assertEqual([(t, m.clock.sec) for t, m in result['/clock']], [(1_500_000_000, 1), (2_000_000_000, 2)])
        self.assertEqual(result['/late'], [])
        self.assertEqual(result['/edge'], [])
        with Reader2(out_bag) as reader:
            qos_by_topic = {conn.topic: conn.ext.offered_qos_profiles for conn in reader.connections}
        self.assertEqual(qos_by_topic, {'/clock': self._profiles([latched]), '/late': self._profiles([]),
                                        '/edge': self._profiles([])})
        with self.assertRaisesRegex(AssertionError, '^Delete Output Directory first!$'):
            wrapper.crop(str(out_bag), 0.0, 10.0)

        # Float bounds are passed through unrounded: 1.07 * 1e9 is just above 1_070_000_000, so that msg is kept
        float_bag = self._write_bag('bag_float', [('/clock', 'rosgraph_msgs/msg/Clock', [],
                                                   [(1_070_000_000, clock_msgs[0][1])])])
        with redirect_stdout(io.StringIO()):
            float_wrapper = Ros2BagWrapper(float_bag, None)
        float_wrapper.crop(self.root / 'crop_float', 0.0, 1.07)
        self.assertEqual([t for t, _ in self._read_ros2(self.root / 'crop_float')['/clock']], [1_070_000_000])

    # ============================== Writing ==============================

    def test_write_data_to_ros2_bag(self):
        """Each Data object gets one connection; write times are the exact header stamps in ns."""
        poses = _StampedPoseData('map', [Decimal('1.000000001'), Decimal('1700000000.123456789')])
        points = _StampedPoseData('odom', [Decimal('3.25')])
        bag = self.root / 'written'
        with redirect_stdout(io.StringIO()):
            Ros2BagWrapper.write_data_to_ros2_bag(str(bag), [poses, points], ['/poses', '/points'], [None, 'Point'],
                                                  None)
        self.assertEqual(poses.type_calls, [(ROSMsgLibType.ROSBAGS,)])
        self.assertEqual(points.type_calls, [(ROSMsgLibType.ROSBAGS, 'Point')])
        with Reader2(bag) as reader:
            msgtypes = {conn.topic: conn.msgtype for conn in reader.connections}
        self.assertEqual(msgtypes, {'/poses': 'geometry_msgs/msg/PoseStamped',
                                    '/points': 'geometry_msgs/msg/PointStamped'})
        result = self._read_ros2(bag)
        self.assertEqual([t for t, _ in result['/poses']], [1_000_000_001, 1_700_000_000_123_456_789])
        self.assertEqual([m.pose.position.x for _, m in result['/poses']], [0.5, 1.5])
        self.assertEqual([(t, m.point.x, m.header.frame_id) for t, m in result['/points']],
                         [(3_250_000_000, 0.5, 'odom')])

    # ============================== Mappings ==============================

    def test_flattened_mappings_for_every_supported_type(self):
        """Every supported type flattens to the locked key order; only CameraInfo renames (d/k/r/p)."""
        wrapper = self._bare_wrapper()
        self.assertEqual(list(Ros2BagWrapper.msg_mapping_ros2_to_ros1.keys()), list(FLAT_MAPPING_KEYS.keys()))
        for ros2_type, ros1_type in Ros2BagWrapper.msg_mapping_ros2_to_ros1.items():
            self.assertEqual(ros1_type, ros2_type)
        renames = {'d': 'D', 'k': 'K', 'r': 'R', 'p': 'P'}
        for msg_type, keys in FLAT_MAPPING_KEYS.items():
            expected: List[Tuple[str, str]] = []
            for key in keys:
                if msg_type == "sensor_msgs/msg/CameraInfo" and key in renames:
                    expected.append((key, renames[key]))
                else:
                    expected.append((key, key))
            self.assertEqual(list(wrapper._solve_for_all_mappings(None, msg_type).items()), expected, msg_type)

    def test_nested_mapping_structure(self):
        """Raw 2-to-1 maps nest child maps as (ros1_name, child_map) tuples."""
        wrapper = self._bare_wrapper()
        header_map = {"stamp": ("stamp", {"sec": "sec", "nanosec": "nanosec"}), "frame_id": "frame_id"}
        self.assertEqual(wrapper._get_mapping_2to1("std_msgs/msg/Header"), header_map)
        self.assertEqual(wrapper._get_mapping_2to1("rosgraph_msgs/msg/Clock"),
                         {"clock": ("clock", {"sec": "sec", "nanosec": "nanosec"})})
        self.assertEqual(wrapper._get_mapping_2to1("sensor_msgs/msg/PointCloud2")["fields"],
                         ("fields", {"name": "name", "offset": "offset", "datatype": "datatype", "count": "count"}))
        with self.assertRaisesRegex(ValueError, '^Currently unsupported msg_type: std_msgs/msg/String$'):
            wrapper._get_mapping_2to1('std_msgs/msg/String')

    def test_invert_map_and_1to2(self):
        """Inversion swaps keys/values recursively; only 2-tuples are treated as nested maps."""
        wrapper = self._bare_wrapper()
        inverted = wrapper._invert_map({'a': 'b', 'c': ('d', {'e': 'f'}), 'x': ('y', 'z', 'w')})
        self.assertEqual(inverted, {'b': 'a', 'd': ('c', {'f': 'e'}), ('y', 'z', 'w'): 'x'})
        camera_1to2 = wrapper._get_mapping_1to2("sensor_msgs/msg/CameraInfo")
        self.assertEqual((camera_1to2['D'], camera_1to2['K'], camera_1to2['R'], camera_1to2['P']), ('d', 'k', 'r', 'p'))
        self.assertEqual(camera_1to2['roi'][0], 'roi')
        self.assertEqual(camera_1to2['header'], ('header', {'stamp': ('stamp', {'sec': 'sec', 'nanosec': 'nanosec'}),
                                                            'frame_id': 'frame_id'}))

    def test_solve_for_all_mappings_argument_handling(self):
        """No map and no type raises; both given warns and solves the given map in place."""
        wrapper = self._bare_wrapper()
        with self.assertRaisesRegex(ValueError, '^No map provided and no msg_type specified to generate initial map.$'):
            wrapper._solve_for_all_mappings(None, None)
        given = {'top': ('TOP', {'leaf': 'LEAF', 'deep': ('DEEP', {'z': 'Z'})}), 'plain': 'PLAIN'}
        out = io.StringIO()
        with redirect_stdout(out):
            solved = wrapper._solve_for_all_mappings(given, 'std_msgs/msg/Header')
        self.assertEqual(out.getvalue(), "WARNING: msg_type provided, but map is already defined. Using provided map "
                                         "and ignoring msg_type.\n")
        self.assertIs(solved, given)
        self.assertEqual(list(solved.items()), [('plain', 'PLAIN'), ('top.leaf', 'TOP.LEAF'), ('top.deep.z', 'TOP.DEEP.Z')])

    # ============================== ROS1 message instances ==============================

    def test_get_default_param(self):
        """Default values per annotation string, nested msgs via the ROS1 typestore, unknown raises."""
        wrapper = self._bare_wrapper()
        self.assertIsNone(wrapper._get_default_param("<class 'inspect._empty'>", None))
        self.assertIsNone(wrapper._get_default_param('ClassVar[str]', None))
        self.assertEqual(wrapper._get_default_param('int', None), 0)
        self.assertEqual(wrapper._get_default_param('str', None), '')
        self.assertIs(wrapper._get_default_param('bool', None), False)
        self.assertIsInstance(wrapper._get_default_param('float', None), float)
        self.assertEqual(wrapper._get_default_param('float', None), 0.0)
        empty = wrapper._get_default_param('np.ndarray[None, np.dtype[np.uint8]]', None)
        self.assertEqual((empty.shape, empty.dtype), ((0,), np.float64))
        point = wrapper._get_default_param('geometry_msgs__msg__Point', None)
        self.assertEqual(point.__msgtype__, 'geometry_msgs/msg/Point')
        self.assertEqual((point.x, point.y, point.z), (0.0, 0.0, 0.0))
        with self.assertRaisesRegex(NotImplementedError, '^Unspecified default value: complex$'):
            wrapper._get_default_param('complex', None)

    def test_ros1_instance_cache_and_defaults(self):
        """Instances are cached as pickles and returned as fresh copies; Header gets seq=0."""
        wrapper = self._bare_wrapper()
        header = wrapper._get_ros1_msg_instance('std_msgs/msg/Header', None)
        self.assertEqual((header.seq, header.frame_id, header.stamp.sec, header.stamp.nanosec), (0, '', 0, 0))
        self.assertIn('std_msgs/msg/Header', wrapper.ros1_msg_instances)
        self.assertIn('builtin_interfaces/msg/Time', wrapper.ros1_msg_instances)
        header.frame_id = 'changed'
        again = wrapper._get_ros1_msg_instance('std_msgs/msg/Header', None)
        self.assertIsNot(again, header)
        self.assertEqual(again.frame_id, '')
        self.assertEqual(pickle.loads(wrapper.ros1_msg_instances['std_msgs/msg/Header']).frame_id, '')

    def test_ros1_instance_lists_sized_from_ros2_and_tf_not_cached(self):
        """List fields are sized from the ROS2 message; TFMessage is never cached."""
        wrapper = self._bare_wrapper()
        wrapper.typestore1.register(get_types_from_msg('geometry_msgs/TransformStamped[] transforms',
                                                       'tf2_msgs/msg/TFMessage'))
        tf_ros2 = SimpleNamespace(transforms=[object(), object(), object()])
        tf_ros1 = wrapper._get_ros1_msg_instance('tf2_msgs/msg/TFMessage', tf_ros2)
        self.assertEqual(len(tf_ros1.transforms), 3)
        self.assertEqual(tf_ros1.transforms[0].__msgtype__, 'geometry_msgs/msg/TransformStamped')
        self.assertIsNot(tf_ros1.transforms[0], tf_ros1.transforms[1])
        self.assertNotIn('tf2_msgs/msg/TFMessage', wrapper.ros1_msg_instances)
        tf_ros1_b = wrapper._get_ros1_msg_instance('tf2_msgs/msg/TFMessage', SimpleNamespace(transforms=[object()]))
        self.assertEqual(len(tf_ros1_b.transforms), 1)

        # NOTE: locks current behaviour; suspected bug: cached instances ignore list sizes of later ROS2 msgs
        cloud = wrapper._get_ros1_msg_instance('sensor_msgs/msg/PointCloud2', SimpleNamespace(fields=[1, 2]))
        cloud_b = wrapper._get_ros1_msg_instance('sensor_msgs/msg/PointCloud2', SimpleNamespace(fields=[1, 2, 3, 4]))
        self.assertEqual((len(cloud.fields), len(cloud_b.fields)), (2, 2))

        # NOTE: locks current behaviour; suspected bug: Path holds a list of poses but is cached like fixed-size msgs
        path_ros2 = SimpleNamespace(poses=[object(), object()])
        path = wrapper._get_ros1_msg_instance('nav_msgs/msg/Path', path_ros2)
        self.assertIn('nav_msgs/msg/Path', wrapper.ros1_msg_instances)
        path_b = wrapper._get_ros1_msg_instance('nav_msgs/msg/Path', SimpleNamespace(poses=[object()] * 5))
        self.assertEqual((len(path.poses), len(path_b.poses)), (2, 2))

    def test_ros1_instance_list_edge_cases(self):
        """Nested lists raise NotImplementedError; an unmapped list field hits an unbound list size."""
        wrapper = self._bare_wrapper()

        class NestedList:
            def __init__(self, x: 'list[list[int]]'):
                self.x = x

        class UnmappedList:
            def __init__(self, zz: 'list[int]'):
                self.zz = zz

        wrapper.typestore1 = SimpleNamespace(types={'geometry_msgs/msg/Point': NestedList})
        with self.assertRaisesRegex(NotImplementedError, '^ROS Messages with nested lists are not supported.$'):
            wrapper._get_ros1_msg_instance('geometry_msgs/msg/Point', SimpleNamespace(x=[[1]]))
        wrapper.typestore1 = SimpleNamespace(types={'geometry_msgs/msg/Point': UnmappedList})
        # NOTE: locks current behaviour; suspected bug: list_size is never set when no ROS2 attribute matches
        with self.assertRaises(UnboundLocalError):
            wrapper._get_ros1_msg_instance('geometry_msgs/msg/Point', SimpleNamespace(x=1.0))

    def test_iterate_and_assign_lists_and_errors(self):
        """Lists are assigned element-wise over the ROS1 length; mismatches and missing attrs raise."""
        wrapper = self._bare_wrapper()
        ros2 = SimpleNamespace(a=[SimpleNamespace(v=1), SimpleNamespace(v=2)], s=SimpleNamespace(t=3))
        ros1 = SimpleNamespace(a=[SimpleNamespace(v=0), SimpleNamespace(v=0)], s=SimpleNamespace(t=0))
        wrapper._iterate_and_assign(['a', 'v'], ['a', 'v'], ros2, ros1, 'm/msg/T')
        wrapper._iterate_and_assign(['s', 't'], ['s', 't'], ros2, ros1, 'm/msg/T')
        self.assertEqual(([e.v for e in ros1.a], ros1.s.t), ([1, 2], 3))

        shorter = SimpleNamespace(a=[SimpleNamespace(v=0)])
        wrapper._iterate_and_assign(['a', 'v'], ['a', 'v'], ros2, shorter, 'm/msg/T')
        self.assertEqual(shorter.a[0].v, 1)
        longer = SimpleNamespace(a=[SimpleNamespace(v=0), SimpleNamespace(v=0), SimpleNamespace(v=0)])
        with self.assertRaises(IndexError):
            wrapper._iterate_and_assign(['a', 'v'], ['a', 'v'], ros2, longer, 'm/msg/T')

        with self.assertRaisesRegex(RuntimeError, r'^Attempting to assign list object to single object \(or visa '
                                                  r'versa\)\. Double check mappings in _get_mapping_2to1\(\)\.$'):
            wrapper._iterate_and_assign(['a', 'v'], ['s', 't'], ros2, ros1, 'm/msg/T')
        deep = SimpleNamespace(b=SimpleNamespace(c=[SimpleNamespace(v=0)]))
        with self.assertRaisesRegex(RuntimeError, '^List attributes found at different depths; this should not happen'):
            wrapper._iterate_and_assign(['a', 'v'], ['b', 'c', 'v'], ros2, deep, 'm/msg/T')
        with self.assertRaisesRegex(Exception, r"^Attribute 'zz' to set somewhere in m/msg/T doesn't exist! Double "
                                               r"check values in self\._get_mapping_2to1\(\)\.$"):
            wrapper._iterate_and_assign(['s', 't'], ['zz'], ros2, SimpleNamespace(), 'm/msg/T')

    # ============================== Export to ROS1 ==============================

    def test_qos_durabilities_from_yaml_string_or_objects(self):
        """Durability codes come from rosbag2's YAML string (rosbags < 0.10) or from parsed Qos objects."""
        yaml_profiles = ("- history: 3\n  depth: 0\n  reliability: 1\n  durability: 1\n"
                         "- history: 1\n  depth: 10\n  reliability: 2\n  durability: 2\n")
        self.assertEqual(Ros2BagWrapper._qos_durabilities(yaml_profiles), [1, 2])
        self.assertEqual(Ros2BagWrapper._qos_durabilities(''), [])
        parsed = [SimpleNamespace(durability=SimpleNamespace(value=2)), SimpleNamespace(durability=SimpleNamespace(value=0))]
        self.assertEqual(Ros2BagWrapper._qos_durabilities(parsed), [2, 0])
        self.assertEqual(Ros2BagWrapper._qos_durabilities([]), [])

    def test_export_as_ros1_fields_latching_and_skips(self):
        """Exact ROS1 field values, latching from single-QoS durability, unsupported topics skipped."""
        types = self.ts2.types
        clock = types['rosgraph_msgs/msg/Clock'](clock=types['builtin_interfaces/msg/Time'](sec=3, nanosec=7))
        pose_a = self._pose_stamped(1, 'map', (1.5, -2.0, 3.25), (0.1, 0.2, 0.3, 0.9))
        pose_b = self._pose_stamped(2, 'odom', (-4.0, 5.5, 0.125), (0.0, -0.6, 0.0, 0.8))
        field = types['sensor_msgs/msg/PointField']
        cloud = types['sensor_msgs/msg/PointCloud2'](
            header=self._header(4, 5, 'lidar'), height=1, width=2,
            fields=[field(name='x', offset=0, datatype=7, count=1), field(name='i', offset=4, datatype=2, count=3)],
            is_bigendian=False, point_step=8, row_step=16, data=np.arange(16, dtype=np.uint8), is_dense=True)
        path = types['nav_msgs/msg/Path'](header=self._header(9, 1, 'world'), poses=[pose_a, pose_b])
        twist = types['geometry_msgs/msg/Twist'](linear=types['geometry_msgs/msg/Vector3'](x=1.0, y=2.0, z=3.0),
                                                 angular=types['geometry_msgs/msg/Vector3'](x=-1.0, y=-2.0, z=-3.5))
        volatile = self._qos(self.durability_volatile)
        bag = self._write_bag('bag', [
            ('/clock', 'rosgraph_msgs/msg/Clock', [volatile], [(5, clock)]),
            ('/pose', 'geometry_msgs/msg/PoseStamped', [self._qos(self.durability_transient_local)], [(6, pose_a)]),
            ('/str', 'std_msgs/msg/String', [], [(7, self._string('skipped'))]),
            ('/cloud', 'sensor_msgs/msg/PointCloud2', [volatile, volatile], [(8, cloud)]),
            ('/path', 'nav_msgs/msg/Path', [], [(9, path)]),
            ('/twist', 'geometry_msgs/msg/Twist', [self._qos(self.durability_system_default)], [(10, twist)])])
        with redirect_stdout(io.StringIO()):
            wrapper = Ros2BagWrapper(bag, None)
        out_bag = self.root / 'out.bag'
        out = io.StringIO()
        with redirect_stdout(out):
            wrapper.export_as_ros1(str(out_bag), None)
        self.assertEqual(out.getvalue(), NO_EXTERNAL_MSGS + "No mapping currently provided for std_msgs/msg/String, "
                                                            "skipping...\n")
        self.assertIn('std_msgs/msg/Header', wrapper.ros1_msg_instances)

        msgs: Dict[str, Tuple[int, Any]] = {}
        with Reader1(out_bag) as reader:
            conns = [(c.topic, c.msgtype, c.ext.latching) for c in reader.connections]
            for conn, timestamp, rawdata in reader.messages():
                msgs[conn.topic] = (timestamp, self.ts1.deserialize_ros1(rawdata, conn.msgtype))
        self.assertEqual(conns, [('/clock', 'rosgraph_msgs/msg/Clock', 0),
                                 ('/pose', 'geometry_msgs/msg/PoseStamped', 1),
                                 ('/cloud', 'sensor_msgs/msg/PointCloud2', None),
                                 ('/path', 'nav_msgs/msg/Path', None),
                                 ('/twist', 'geometry_msgs/msg/Twist', None)])
        self.assertEqual(sorted(msgs.keys()), ['/clock', '/cloud', '/path', '/pose', '/twist'])
        self.assertEqual([msgs[t][0] for t in ['/clock', '/pose', '/cloud', '/path', '/twist']], [5, 6, 8, 9, 10])
        self.assertEqual((msgs['/clock'][1].clock.sec, msgs['/clock'][1].clock.nanosec), (3, 7))

        pose = msgs['/pose'][1]
        self.assertEqual((pose.header.seq, pose.header.frame_id, pose.header.stamp.sec, pose.header.stamp.nanosec),
                         (0, 'map', 1, 7))
        self.assertEqual((pose.pose.position.x, pose.pose.position.y, pose.pose.position.z), (1.5, -2.0, 3.25))
        self.assertEqual((pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z,
                          pose.pose.orientation.w), (0.1, 0.2, 0.3, 0.9))

        ros1_cloud = msgs['/cloud'][1]
        self.assertEqual((ros1_cloud.header.frame_id, ros1_cloud.header.stamp.sec, ros1_cloud.header.stamp.nanosec,
                          ros1_cloud.height, ros1_cloud.width, ros1_cloud.is_bigendian, ros1_cloud.point_step,
                          ros1_cloud.row_step, ros1_cloud.is_dense), ('lidar', 4, 5, 1, 2, False, 8, 16, True))
        self.assertEqual([(f.name, f.offset, f.datatype, f.count) for f in ros1_cloud.fields],
                         [('x', 0, 7, 1), ('i', 4, 2, 3)])
        np.testing.assert_array_equal(ros1_cloud.data, np.arange(16, dtype=np.uint8))

        ros1_path = msgs['/path'][1]
        self.assertEqual((ros1_path.header.frame_id, ros1_path.header.stamp.sec), ('world', 9))
        path_poses: List[tuple] = []
        for p in ros1_path.poses:
            path_poses.append((p.header.frame_id, p.header.stamp.sec, p.pose.position.x, p.pose.position.y,
                               p.pose.position.z, p.pose.orientation.y, p.pose.orientation.w))
        self.assertEqual(path_poses, [('map', 1, 1.5, -2.0, 3.25, 0.2, 0.9), ('odom', 2, -4.0, 5.5, 0.125, -0.6, 0.8)])

        ros1_twist = msgs['/twist'][1]
        self.assertEqual((ros1_twist.linear.x, ros1_twist.linear.y, ros1_twist.linear.z, ros1_twist.angular.x,
                          ros1_twist.angular.y, ros1_twist.angular.z), (1.0, 2.0, 3.0, -1.0, -2.0, -3.5))

    def test_export_as_ros1_existing_output_raises(self):
        """An existing output path raises after the ROS1 typestore has been prepared."""
        bag = self._string_bag('bag', {'/a': 1})
        with redirect_stdout(io.StringIO()):
            wrapper = Ros2BagWrapper(bag, None)
        existing = self.root / 'exists.bag'
        existing.write_bytes(b'')
        with redirect_stdout(io.StringIO()), \
                self.assertRaisesRegex(AssertionError, '^Delete Output Directory first!$'):
            wrapper.export_as_ros1(existing, None)
        self.assertEqual(wrapper.ros1_msg_instances, {})
        self.assertIn('std_msgs/msg/Header', wrapper.typestore1.types)


if __name__ == "__main__":
    unittest.main()
