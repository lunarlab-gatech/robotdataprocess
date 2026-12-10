import matplotlib
matplotlib.use('Agg')
from decimal import Decimal
from io import StringIO
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path
from robotdataprocess import CoordinateFrame, LiDARData, PathData, ROSMsgLibType, Ros2BagWrapper
from rosbags.typesys import Stores, get_typestore
import struct
import tempfile
from typing import List, Optional, Tuple
import unittest
from unittest import mock


def _make_lidar(point_clouds: List[np.ndarray], channels: Optional[List[np.ndarray]] = None,
                timestamps: Optional[list] = None, frame: CoordinateFrame = CoordinateFrame.FLU) -> LiDARData:
    """ Builds an in-memory LiDARData with timestamps 0, 1, 2, ... unless given. """
    if timestamps is None:
        timestamps = list(range(len(point_clouds)))
    return LiDARData("lidar", timestamps, point_clouds, channels, frame)


def _write_pointcloud2_bag(bag_path: Path, topic: str, msgs: List[Tuple[int, int, str, list, int, bool, bytes]]) -> None:
    """
    Writes a ROS2 bag of PointCloud2 messages, each given as (sec, nanosec, frame_id, fields, point_step,
    is_bigendian, data) with fields a list of (name, offset, datatype) triples.
    """
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    PointCloud2 = typestore.types['sensor_msgs/msg/PointCloud2']
    PointField = typestore.types['sensor_msgs/msg/PointField']
    Header = typestore.types['std_msgs/msg/Header']
    Time = typestore.types['builtin_interfaces/msg/Time']
    with Ros2BagWrapper._create_writer2(bag_path) as writer:
        conn = writer.add_connection(topic, PointCloud2.__msgtype__, typestore=typestore)
        for sec, nanosec, frame_id, fields, point_step, is_bigendian, data in msgs:
            point_fields = []
            for name, offset, datatype in fields:
                point_fields.append(PointField(name=name, offset=offset, datatype=datatype, count=1))
            num_points = len(data) // point_step
            msg = PointCloud2(header=Header(stamp=Time(sec=sec, nanosec=nanosec), frame_id=frame_id),
                              height=1, width=num_points, fields=point_fields, is_bigendian=is_bigendian,
                              point_step=point_step, row_step=point_step * num_points,
                              data=np.frombuffer(data, dtype=np.uint8), is_dense=True)
            stamp_ns = sec * 1_000_000_000 + nanosec
            writer.write(conn, stamp_ns, typestore.serialize_cdr(msg, PointCloud2.__msgtype__))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestLiDARDataInitEqLock(unittest.TestCase):

    def test_init_defaults_and_channel_dtype_assert(self):
        """ Test default attributes and that non-uint16 channels fail the dtype assertion. """
        lidar = _make_lidar([np.ones((2, 3))], [np.array([1, 2], dtype=np.uint16)])
        self.assertIsNone(lidar.data_mask)
        self.assertEqual(lidar.transformations, [])
        self.assertIsNone(lidar._invalidate_cache())
        with self.assertRaisesRegex(AssertionError, "Channels must be np.uint16"):
            _make_lidar([np.ones((2, 3))], [np.array([1, 2], dtype=np.int32)])

    def test_eq_every_branch(self):
        """ Test __eq__ for each field that can differ, plus equality with and without channels. """
        pcs = [np.array([[1.0, 2.0, 3.0]]), np.array([[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])]
        chans = [np.array([1], dtype=np.uint16), np.array([2, 3], dtype=np.uint16)]
        base = _make_lidar(pcs, chans)

        self.assertTrue(base == _make_lidar([p.copy() for p in pcs], [c.copy() for c in chans]))
        self.assertTrue(_make_lidar(pcs) == _make_lidar([p.copy() for p in pcs]))
        self.assertEqual(base.__eq__("not lidar"), NotImplemented)
        self.assertFalse(base == LiDARData("other", [0, 1], pcs, chans, CoordinateFrame.FLU))
        self.assertFalse(base == _make_lidar(pcs, chans, frame=CoordinateFrame.NED))
        self.assertFalse(base == _make_lidar(pcs[:1], chans, timestamps=[0, 1]))
        self.assertFalse(base == _make_lidar([pcs[0], pcs[1] + 1.0], chans))
        self.assertFalse(base == _make_lidar(pcs, None))
        self.assertFalse(_make_lidar(pcs, None) == base)
        self.assertFalse(base == _make_lidar(pcs, chans[:1]))
        self.assertFalse(base == _make_lidar(pcs, [chans[0], np.array([2, 4], dtype=np.uint16)]))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestLiDARDataFromNpyLock(unittest.TestCase):

    def test_numeric_sort_and_channels(self):
        """ Test files are ordered numerically (not lexically) and the 4th column becomes uint16 channels. """
        with tempfile.TemporaryDirectory() as tmp_dir:
            np.save(Path(tmp_dir) / '10.npy', np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32))
            np.save(Path(tmp_dir) / '2.5.npy', np.array([[5.0, -6.0, 7.5, 65535.0], [0.0, 0.0, 0.0, 9.0]],
                                                        dtype=np.float32))
            np.save(Path(tmp_dir) / '0.75.npy', np.array([[-1.5, 0.25, 8.0, 0.0]], dtype=np.float32))
            lidar = LiDARData.from_npy_files(tmp_dir, "robot", CoordinateFrame.ENU)

            np.testing.assert_array_equal(lidar.timestamps, [Decimal('0.75'), Decimal('2.5'), Decimal('10')])
            self.assertEqual(lidar.frame, CoordinateFrame.ENU)
            np.testing.assert_array_equal(lidar.point_clouds[0], [[-1.5, 0.25, 8.0]])
            np.testing.assert_array_equal(lidar.point_clouds[1], [[5.0, -6.0, 7.5], [0.0, 0.0, 0.0]])
            np.testing.assert_array_equal(lidar.point_clouds[2], [[1.0, 2.0, 3.0]])
            expected_channels = [[0], [65535, 9], [4]]
            for chan, expected in zip(lidar.channels, expected_channels):
                self.assertEqual(chan.dtype, np.uint16)
                np.testing.assert_array_equal(chan, expected)

    def test_three_columns_no_channels(self):
        """ Test (N, 3) files give channels None. """
        with tempfile.TemporaryDirectory() as tmp_dir:
            np.save(Path(tmp_dir) / '1.npy', np.array([[1.0, 2.0, 3.0]]))
            lidar = LiDARData.from_npy_files(Path(tmp_dir), "robot", CoordinateFrame.FLU)
            self.assertIsNone(lidar.channels)
            np.testing.assert_array_equal(lidar.point_clouds[0], [[1.0, 2.0, 3.0]])

    def test_mixed_widths_and_bad_shape_assert(self):
        """ Test a later file with a different column count, or a 5-column first file, fails an assertion. """
        with tempfile.TemporaryDirectory() as tmp_dir:
            np.save(Path(tmp_dir) / '1.npy', np.ones((2, 4)))
            np.save(Path(tmp_dir) / '2.npy', np.ones((2, 3)))
            with self.assertRaises(AssertionError):
                LiDARData.from_npy_files(tmp_dir, "robot", CoordinateFrame.FLU)
        with tempfile.TemporaryDirectory() as tmp_dir:
            np.save(Path(tmp_dir) / '1.npy', np.ones((2, 5)))
            with self.assertRaises(AssertionError):
                LiDARData.from_npy_files(tmp_dir, "robot", CoordinateFrame.FLU)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestLiDARDataFromRos2BagLock(unittest.TestCase):

    RING_FIELDS = [('x', 0, 7), ('y', 4, 7), ('z', 8, 7), ('ring', 16, 4)]

    def test_ring_padding_big_endian(self):
        """ Test inter-field and trailing padding, big-endian data, ring channels, and first-message frame_id. """
        data1 = struct.pack('>fffxxxxHxx', 1.5, -2.25, 3.0, 7) + struct.pack('>fffxxxxHxx', 0.0, 0.0, 0.0, 2)
        data2 = struct.pack('>fffxxxxHxx', -4.0, 5.5, 0.125, 15)
        with tempfile.TemporaryDirectory() as tmp_dir:
            bag_path = Path(tmp_dir) / 'bag'
            _write_pointcloud2_bag(bag_path, '/points', [(1, 500000000, 'lidar_a', self.RING_FIELDS, 20, True, data1),
                                                         (2, 250000000, 'other', self.RING_FIELDS, 20, True, data2)])
            lidar = LiDARData.from_ros2_bag(bag_path, '/points', CoordinateFrame.NED)

        self.assertEqual(lidar.frame_id, 'lidar_a')
        self.assertEqual(lidar.frame, CoordinateFrame.NED)
        np.testing.assert_array_equal(lidar.timestamps, [Decimal('1.5'), Decimal('2.25')])
        self.assertEqual(lidar.point_clouds[0].dtype, np.float32)
        np.testing.assert_array_equal(lidar.point_clouds[0], [[1.5, -2.25, 3.0], [0.0, 0.0, 0.0]])
        np.testing.assert_array_equal(lidar.point_clouds[1], [[-4.0, 5.5, 0.125]])
        self.assertEqual(len(lidar.channels), 2)
        np.testing.assert_array_equal(lidar.channels[0], np.array([7, 2], dtype=np.uint16))
        np.testing.assert_array_equal(lidar.channels[1], np.array([15], dtype=np.uint16))

    def test_no_ring_reordered_fields_little_endian(self):
        """ Test fields are mapped by name (z, x, y order on the wire) with no channels and no padding. """
        data = struct.pack('<fff', 3.0, 1.0, 2.0) + struct.pack('<fff', -0.5, 8.0, -9.0)
        fields = [('z', 0, 7), ('x', 4, 7), ('y', 8, 7)]
        with tempfile.TemporaryDirectory() as tmp_dir:
            bag_path = Path(tmp_dir) / 'bag'
            _write_pointcloud2_bag(bag_path, '/points', [(0, 1, 'lidar_b', fields, 12, False, data)])
            lidar = LiDARData.from_ros2_bag(str(bag_path), '/points', CoordinateFrame.FLU)

        self.assertIsNone(lidar.channels)
        np.testing.assert_array_equal(lidar.point_clouds[0], [[1.0, 2.0, 3.0], [8.0, -9.0, -0.5]])
        np.testing.assert_array_equal(lidar.timestamps, [Decimal('1e-09')])

    def test_unsupported_datatype_raises(self):
        """ Test a FLOAT64 (datatype 8) field raises ValueError naming the field. """
        data = struct.pack('<fffd', 1.0, 2.0, 3.0, 4.0)
        fields = [('x', 0, 7), ('y', 4, 7), ('z', 8, 7), ('intensity', 12, 8)]
        with tempfile.TemporaryDirectory() as tmp_dir:
            bag_path = Path(tmp_dir) / 'bag'
            _write_pointcloud2_bag(bag_path, '/points', [(0, 0, 'lidar', fields, 20, False, data)])
            with self.assertRaisesRegex(ValueError, "Unsupported field datatype 8 for field intensity"):
                LiDARData.from_ros2_bag(bag_path, '/points', CoordinateFrame.FLU)

    def test_mixed_ring_messages_misalign_channels(self):
        """ Test a bag whose first message lacks ring but second has it keeps only one channels entry. """
        data1 = struct.pack('<fff', 1.0, 2.0, 3.0)
        data2 = struct.pack('<fffxxxxHxx', 4.0, 5.0, 6.0, 9)
        with tempfile.TemporaryDirectory() as tmp_dir:
            bag_path = Path(tmp_dir) / 'bag'
            _write_pointcloud2_bag(bag_path, '/points', [(0, 0, 'lidar', [('x', 0, 7), ('y', 4, 7), ('z', 8, 7)],
                                                          12, False, data1),
                                                         (1, 0, 'lidar', self.RING_FIELDS, 20, False, data2)])
            lidar = LiDARData.from_ros2_bag(bag_path, '/points', CoordinateFrame.FLU)

        # NOTE: locks current behaviour; suspected bug: channels[0] belongs to point_clouds[1] (lists misaligned)
        self.assertEqual(len(lidar.point_clouds), 2)
        self.assertEqual(len(lidar.channels), 1)
        np.testing.assert_array_equal(lidar.channels[0], [9])


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestLiDARDataTransformsLock(unittest.TestCase):

    def _make_scan_data(self) -> LiDARData:
        """ Builds three scans with distinct values, the middle one holding invalid rows and channels. """
        pcs = [np.array([[9.0, 9.0, 9.0]]),
               np.array([[0.0, 0.0, 0.0], [np.nan, np.nan, np.nan], [1.0, np.nan, 2.0], [3.0, -4.0, 5.0]]),
               np.array([[6.0, 7.0, 8.0]])]
        chans = [np.array([0], dtype=np.uint16), np.array([1, 2, 3, 4], dtype=np.uint16),
                 np.array([5], dtype=np.uint16)]
        return _make_lidar(pcs, chans, timestamps=[Decimal('1'), Decimal('2'), Decimal('3')])

    def test_get_point_cloud_masks_invalid_and_copies(self):
        """ Test all-zero and all-NaN rows become NaN, partial NaN rows are kept, and outputs are copies. """
        lidar = self._make_scan_data()
        pts, chans = lidar.get_point_cloud_at_index(1)
        self.assertEqual(pts.dtype, np.float32)
        np.testing.assert_array_equal(pts, [[np.nan] * 3, [np.nan] * 3, [1.0, np.nan, 2.0], [3.0, -4.0, 5.0]])
        np.testing.assert_array_equal(chans, [1, 2, 3, 4])
        pts[3] = 100.0
        chans[0] = 99
        np.testing.assert_array_equal(lidar.point_clouds[1][3], [3.0, -4.0, 5.0])
        self.assertEqual(lidar.channels[1][0], 1)

    def test_transformations_applied_in_order(self):
        """ Test transformations run in insertion order ((x + 1) * 2, not x * 2 + 1). """
        lidar = self._make_scan_data()
        lidar.transformations.append(lambda p, c: (p + 1.0, c))
        lidar.transformations.append(lambda p, c: (p * 2.0, None))
        pts, chans = lidar.get_point_cloud_at_index(2)
        np.testing.assert_array_equal(pts, [[14.0, 16.0, 18.0]])
        self.assertIsNone(chans)

    def test_crop_without_end_and_index_remap(self):
        """ Test crop_data with end=None keeps start onward (inclusive) and remaps indices; a second crop raises. """
        lidar = self._make_scan_data()
        lidar.crop_data(Decimal('2'))
        np.testing.assert_array_equal(lidar.data_mask, [False, True, True])
        np.testing.assert_array_equal(lidar.timestamps, [Decimal('2'), Decimal('3')])
        np.testing.assert_array_equal(lidar.get_point_cloud_at_index(1)[0], [[6.0, 7.0, 8.0]])
        with self.assertRaisesRegex(RuntimeError, "multiple times"):
            lidar.crop_data(Decimal('0'), Decimal('5'))

    def test_crop_with_end_inclusive(self):
        """ Test crop_data keeps both boundary timestamps. """
        lidar = self._make_scan_data()
        lidar.crop_data(Decimal('1'), Decimal('2'))
        np.testing.assert_array_equal(lidar.timestamps, [Decimal('1'), Decimal('2')])
        np.testing.assert_array_equal(lidar.get_point_cloud_at_index(0)[0], [[9.0, 9.0, 9.0]])

    def test_make_dense_filters_points_and_channels(self):
        """ Test make_dense drops rows with any non-finite value, filtering channels alike or leaving None. """
        lidar = self._make_scan_data()
        lidar.make_dense()
        pts, chans = lidar.get_point_cloud_at_index(1)
        np.testing.assert_array_equal(pts, [[3.0, -4.0, 5.0]])
        np.testing.assert_array_equal(chans, [4])

        no_chan = _make_lidar([np.array([[np.inf, 1.0, 1.0], [1.0, 2.0, 3.0]])])
        no_chan.make_dense()
        pts, chans = no_chan.get_point_cloud_at_index(0)
        np.testing.assert_array_equal(pts, [[1.0, 2.0, 3.0]])
        self.assertIsNone(chans)

    def test_make_dense_twice_appends_twice(self):
        """ Test calling make_dense twice registers two transformations. """
        lidar = self._make_scan_data()
        lidar.make_dense()
        lidar.make_dense()
        # NOTE: locks current behaviour; suspected bug: `not in` check never matches a freshly defined closure
        self.assertEqual(len(lidar.transformations), 2)

    def test_to_FLU_frame_exact(self):
        """ Test NED and ENU rotate (1, 2, 3) to (1, -2, -3) and (2, -1, 3), FLU is a no-op, RDF raises. """
        expected_by_frame = {CoordinateFrame.NED: [1.0, -2.0, -3.0], CoordinateFrame.ENU: [2.0, -1.0, 3.0]}
        for frame, expected in expected_by_frame.items():
            with self.subTest(frame=frame):
                lidar = _make_lidar([np.array([[1.0, 2.0, 3.0]])], frame=frame)
                lidar.to_FLU_frame()
                self.assertEqual(lidar.frame, CoordinateFrame.FLU)
                np.testing.assert_array_equal(lidar.get_point_cloud_at_index(0)[0], [expected])

        flu = _make_lidar([np.array([[1.0, 2.0, 3.0]])], frame=CoordinateFrame.FLU)
        with mock.patch('sys.stdout', new_callable=StringIO) as stdout:
            flu.to_FLU_frame()
        self.assertIn("already in FLU", stdout.getvalue())
        self.assertEqual(flu.transformations, [])

        rdf = _make_lidar([np.array([[1.0, 2.0, 3.0]])], frame=CoordinateFrame.RDF)
        with self.assertRaisesRegex(RuntimeError, "unexpected frame"):
            rdf.to_FLU_frame()
        self.assertEqual(rdf.frame, CoordinateFrame.RDF)

    def test_calculate_point_channels_after_crop(self):
        """ Test channels after cropping: None at cropped-out indices, nearest-laser assignment elsewhere. """
        pcs = [np.array([[1.0, 0.0, 0.0]]),
               np.array([[1.0, 0.0, 0.0], [1.0, 0.0, -0.1], [0.0, 0.0, 0.0]]),
               np.array([[2.0, 0.0, 0.1], [0.0, 3.0, 0.0]])]
        lidar = _make_lidar(pcs)
        lidar.crop_data(Decimal('1'))
        lidar.calculate_point_channels(3, -10.0, 10.0)
        self.assertIsNone(lidar.channels[0])
        # 0 deg -> laser 1, -5.71 deg -> laser 0 (-10), invalid -> 65535, 2.86 deg -> laser 1
        np.testing.assert_array_equal(lidar.channels[1], np.array([1, 0, 65535], dtype=np.uint16))
        np.testing.assert_array_equal(lidar.channels[2], np.array([1, 1], dtype=np.uint16))

    def test_out_of_range_warning_uses_half_spacing(self):
        """ Test with lasers at -10/0/10 deg only points over 15 deg (10 + half of 10) count as out of range. """
        pcs = [np.array([[1.0, 0.0, float(np.tan(np.radians(13.0)))], [1.0, 0.0, float(np.tan(np.radians(17.0)))],
                         [1.0, 0.0, -float(np.tan(np.radians(10.0)))]])]
        lidar = _make_lidar(pcs)
        with mock.patch('sys.stdout', new_callable=StringIO) as stdout:
            lidar.calculate_point_channels(3, -10.0, 10.0)
        self.assertIn("Warning: 1 point(s) had a vertical angle outside", stdout.getvalue())
        self.assertIn("Channel(s) [1] were never assigned", stdout.getvalue())
        np.testing.assert_array_equal(lidar.channels[0], np.array([2, 2, 0], dtype=np.uint16))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestLiDARDataBuildGlobalMapLock(unittest.TestCase):

    def _make_path(self, orientations: Optional[list] = None) -> PathData:
        """ Builds a two-pose FLU path at t = 0 and 10 moving from the origin to (10, 20, -30). """
        if orientations is None:
            orientations = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]
        return PathData("world", [0.0, 10.0], np.array([[0.0, 0.0, 0.0], [10.0, 20.0, -30.0]]),
                        np.array(orientations), CoordinateFrame.FLU)

    def test_frame_mismatch_raises(self):
        """ Test a LiDAR frame differing from the path frame raises ValueError. """
        lidar = _make_lidar([np.ones((1, 3))], frame=CoordinateFrame.NED)
        with self.assertRaisesRegex(ValueError, "must match PathData frame"):
            LiDARData.build_global_map(lidar, self._make_path())

    def test_stride_drops_out_of_range_and_maps_index(self):
        """ Test stride 2 over t=[-1,0,5,10,12] keeps only scan 2 (t=5), translated by the interpolated (5,10,-15). """
        pcs = [np.array([[0.0, 0.0, 0.0]]), np.array([[100.0, 0.0, 0.0]]),
               np.array([[1.0, 2.0, 3.0], [0.5, 0.25, 0.125]]), np.array([[200.0, 0.0, 0.0]]),
               np.array([[0.0, 0.0, 0.0]])]
        lidar = _make_lidar(pcs, timestamps=[-1.0, 0.0, 5.0, 10.0, 12.0])
        with mock.patch('sys.stdout', new_callable=StringIO) as stdout:
            result = LiDARData.build_global_map(lidar, self._make_path(), voxel_size=0.01, scan_stride=2)
        self.assertIn("dropping 2 LiDAR scans", stdout.getvalue())

        self.assertEqual(result.frame_id, "world")
        self.assertEqual(result.frame, CoordinateFrame.FLU)
        self.assertIsNone(result.channels)
        np.testing.assert_array_equal(result.timestamps, [Decimal('0.0')])
        self.assertEqual(result.point_clouds[0].dtype, np.float32)
        map_pts = result.point_clouds[0][np.lexsort(result.point_clouds[0].T[::-1])]
        np.testing.assert_array_equal(map_pts, [[5.5, 10.25, -14.875], [6.0, 12.0, -12.0]])

    def test_rotation_applied(self):
        """ Test a constant 90 deg yaw rotates body (1, 0, 0) to world (0, 1, 0) at the origin. """
        s = float(np.sin(np.pi / 4))
        path = PathData("world", [0.0, 10.0], np.zeros((2, 3)), np.array([[0.0, 0.0, s, s], [0.0, 0.0, s, s]]),
                        CoordinateFrame.FLU)
        lidar = _make_lidar([np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 2.0]])], timestamps=[3.0])
        result = LiDARData.build_global_map(lidar, path, voxel_size=0.01)
        map_pts = result.point_clouds[0][np.lexsort(result.point_clouds[0].T[::-1])]
        np.testing.assert_allclose(map_pts, [[0.0, 0.0, 2.0], [0.0, 1.0, 0.0]], rtol=0, atol=1e-6)

    def test_flush_every_scan_vs_final_flush(self):
        """ Test per-scan flushing re-averages centroids (1.0075) while one final flush averages all (1.01). """
        pcs = [np.array([[1.0, 1.0, 1.0], [1.03, 1.0, 1.0]]), np.array([[-9.0, -19.0, 31.0]])]
        lidar = _make_lidar(pcs, timestamps=[0.0, 10.0])

        flushed = LiDARData.build_global_map(lidar, self._make_path(), voxel_size=1.0, buffer_flush_threshold=1)
        self.assertEqual(flushed.point_clouds[0].shape, (1, 3))
        np.testing.assert_allclose(flushed.point_clouds[0], [[1.0075, 1.0, 1.0]], rtol=0, atol=1e-6)

        # A threshold equal to scan 0's point count flushes after scan 0 too (>=, not >)
        at_threshold = LiDARData.build_global_map(lidar, self._make_path(), voxel_size=1.0, buffer_flush_threshold=2)
        np.testing.assert_allclose(at_threshold.point_clouds[0], [[1.0075, 1.0, 1.0]], rtol=0, atol=1e-6)

        batched = LiDARData.build_global_map(lidar, self._make_path(), voxel_size=1.0)
        np.testing.assert_allclose(batched.point_clouds[0], [[1.01, 1.0, 1.0]], rtol=0, atol=1e-6)

    def test_invalid_points_raise(self):
        """ Test an all-zero point (masked to NaN) raises, asking for make_dense(). """
        lidar = _make_lidar([np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])], timestamps=[5.0])
        with self.assertRaisesRegex(ValueError, "make_dense"):
            LiDARData.build_global_map(lidar, self._make_path())


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestLiDARDataEstimateFOVLock(unittest.TestCase):

    def test_samples_linspace_frames_and_percentiles(self):
        """ Test frames 0, 2, 4 of 5 are sampled (frame 1's -84 deg ignored, all-NaN frame 2 skipped). """
        pcs = [np.array([[1.0, 0.0, 0.0]]), np.array([[1.0, 0.0, -10.0]]), np.array([[0.0, 0.0, 0.0]]),
               np.array([[1.0, 0.0, 50.0]]), np.array([[0.0, 1.0, 1.0]])]
        lidar = _make_lidar(pcs)
        v_min, v_max = lidar.estimate_FOV(n_frames=3)
        # Elevations 0 and 45 deg: 1st percentile 0.45, 99th percentile 44.55
        np.testing.assert_allclose(v_min, 0.45, rtol=1e-6)
        np.testing.assert_allclose(v_max, 44.55, rtol=1e-6)

    def test_n_frames_larger_than_len(self):
        """ Test n_frames above len() samples every frame. """
        lidar = _make_lidar([np.array([[1.0, 0.0, -1.0]]), np.array([[1.0, 0.0, 1.0]])])
        v_min, v_max = lidar.estimate_FOV(n_frames=10)
        np.testing.assert_allclose(v_min, -44.1, rtol=1e-6)
        np.testing.assert_allclose(v_max, 44.1, rtol=1e-6)

    def test_errors(self):
        """ Test non-FLU data and data with no valid points raise RuntimeError. """
        with self.assertRaisesRegex(RuntimeError, "FLU frame"):
            _make_lidar([np.ones((1, 3))], frame=CoordinateFrame.ENU).estimate_FOV()
        with self.assertRaisesRegex(RuntimeError, "No valid points"):
            _make_lidar([np.zeros((2, 3))]).estimate_FOV()


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestLiDARDataExportLock(unittest.TestCase):

    def test_to_npy_files_with_and_without_channels(self):
        """ Test saved arrays (channel column cast to the point dtype) and Decimal-string file names. """
        pcs = [np.array([[1.5, 2.5, 3.5]], dtype=np.float32), np.array([[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
                                                                       dtype=np.float32)]
        chans = [np.array([3], dtype=np.uint16), np.array([65535, 1], dtype=np.uint16)]
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / 'nested' / 'out'
            _make_lidar(pcs, chans, timestamps=[Decimal('0.75'), Decimal('10')]).to_npy_files(out_dir)
            self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ['0.75.npy', '10.npy'])
            saved = np.load(out_dir / '10.npy')
            self.assertEqual(saved.dtype, np.float32)
            np.testing.assert_array_equal(saved, [[4.0, 5.0, 6.0, 65535.0], [7.0, 8.0, 9.0, 1.0]])

            out_plain = Path(tmp_dir) / 'plain'
            _make_lidar(pcs, None, timestamps=[Decimal('0.75'), Decimal('10')]).to_npy_files(str(out_plain))
            np.testing.assert_array_equal(np.load(out_plain / '0.75.npy'), [[1.5, 2.5, 3.5]])


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestLiDARDataVisualizeLock(unittest.TestCase):

    def tearDown(self):
        plt.close('all')

    def _run_update(self, lidar: LiDARData, frame: int):
        """ Runs visualize with FuncAnimation mocked, then calls its update function for one frame. """
        with mock.patch('robotdataprocess.data_types.LiDARData.FuncAnimation') as anim:
            lidar.visualize(interval_ms=7, testing=True)
        self.assertEqual(anim.call_args.kwargs, {'frames': lidar.len(), 'interval': 7, 'blit': False,
                                                 'repeat': False})
        return anim.call_args.args[1](frame)

    def test_update_with_channels(self):
        """ Test update drops NaN points, colours by channel, and titles with len()-1 as the denominator. """
        pcs = [np.array([[1.0, 2.0, 3.0]]), np.array([[0.0, 0.0, 0.0], [4.0, 5.0, 6.0]]), np.ones((1, 3))]
        chans = [np.array([1], dtype=np.uint16), np.array([8, 9], dtype=np.uint16), np.array([2], dtype=np.uint16)]
        scatter, title = self._run_update(_make_lidar(pcs, chans), 1)
        offsets = scatter._offsets3d
        np.testing.assert_array_equal([offsets[0], offsets[1], offsets[2]], [[4.0], [5.0], [6.0]])
        np.testing.assert_array_equal(scatter.get_array(), [9])
        # NOTE: locks current behaviour; suspected bug: denominator should be len(), last frame reads "3/2"
        self.assertEqual(title.get_text(), "LiDAR Frame 2/2")

    def test_update_without_channels_colours_by_z(self):
        """ Test update colours by z when channels are None. """
        pcs = [np.array([[1.0, 2.0, 3.0], [4.0, 5.0, -6.0]])]
        scatter, title = self._run_update(_make_lidar(pcs), 0)
        np.testing.assert_array_equal(scatter.get_array(), [3.0, -6.0])
        self.assertEqual(title.get_text(), "LiDAR Frame 1/0")

    def test_show_called_when_not_testing(self):
        """ Test plt.show is called only when testing is False. """
        lidar = _make_lidar([np.ones((1, 3))])
        with mock.patch('robotdataprocess.data_types.LiDARData.plt.show') as show:
            lidar.visualize()
            show.assert_called_once()
            lidar.visualize(testing=True)
            show.assert_called_once()


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestLiDARDataRosMsgLock(unittest.TestCase):

    def _make_msg_data(self) -> LiDARData:
        """ Builds one scan at t=1.25 with a valid point and an all-zero (NaN) point. """
        pcs = [np.array([[1.5, -2.0, 3.25], [0.0, 0.0, 0.0]])]
        chans = [np.array([7, 300], dtype=np.uint16)]
        return _make_lidar(pcs, chans, timestamps=[Decimal('1.25')])

    def _expected_bytes(self) -> bytes:
        """ Independently packs the expected 24-byte little-endian points. """
        nan = float('nan')
        return struct.pack('<fffHHff', 1.5, -2.0, 3.25, 7, 0, 0.0, 255.0) + \
            struct.pack('<fffHHff', nan, nan, nan, 300, 0, 0.0, 255.0)

    def test_get_ros_msg_type_branches(self):
        """ Test RCLPY/ROSPY go through ModuleImporter and NONE raises. """
        with mock.patch('robotdataprocess.data_types.LiDARData.ModuleImporter') as importer:
            for lib_type in [ROSMsgLibType.RCLPY, ROSMsgLibType.ROSPY]:
                self.assertIs(LiDARData.get_ros_msg_type(lib_type), importer.get_module_attribute.return_value)
            importer.get_module_attribute.assert_called_with('sensor_msgs.msg', 'PointCloud2')
        with self.assertRaises(NotImplementedError):
            LiDARData.get_ros_msg_type(ROSMsgLibType.NONE)

    def test_index_bounds(self):
        """ Test indices -1 and len() raise ValueError. """
        lidar = self._make_msg_data()
        for i in [-1, 1]:
            with self.assertRaisesRegex(ValueError, f"Index {i} is out of bounds"):
                lidar.get_ros_msg(ROSMsgLibType.ROSBAGS, i)

    def test_rosbags_exact_bytes(self):
        """ Test ROSBAGS stamp split, packed bytes, and is_dense False with a NaN point. """
        msg = self._make_msg_data().get_ros_msg(ROSMsgLibType.ROSBAGS, 0)
        self.assertEqual((msg.header.stamp.sec, msg.header.stamp.nanosec), (1, 250000000))
        self.assertEqual(bytes(msg.data), self._expected_bytes())
        self.assertFalse(msg.is_dense)
        self.assertEqual((msg.width, msg.row_step), (2, 48))

        dense = _make_lidar([np.array([[1.0, 2.0, 3.0]])], [np.array([4], dtype=np.uint16)])
        self.assertTrue(dense.get_ros_msg(ROSMsgLibType.ROSBAGS, 0).is_dense)

    def test_nanoseconds_truncated_not_rounded(self):
        """ Test a 0.6 ns fractional part is truncated to nanosec 0 in every message library. """
        lidar = _make_lidar([np.array([[1.0, 2.0, 3.0]])], [np.array([4], dtype=np.uint16)],
                            timestamps=[Decimal('1.0000000006')])
        msg = lidar.get_ros_msg(ROSMsgLibType.ROSBAGS, 0)
        self.assertEqual((msg.header.stamp.sec, msg.header.stamp.nanosec), (1, 0))
        with mock.patch('robotdataprocess.data_types.LiDARData.ModuleImporter') as importer:
            lidar.get_ros_msg(ROSMsgLibType.ROSPY, 0)
        importer.get_module.return_value.Time.assert_called_once_with(secs=1, nsecs=0)

    def test_rclpy_and_rospy_messages(self):
        """ Test RCLPY/ROSPY messages via mocked ModuleImporter: stamps, fields, sizes, and raw bytes. """
        for lib_type in [ROSMsgLibType.RCLPY, ROSMsgLibType.ROSPY]:
            with self.subTest(lib_type=lib_type), \
                 mock.patch('robotdataprocess.data_types.LiDARData.ModuleImporter') as importer:
                classes = {}

                # Hand out one distinct mock class per (module, name)
                def get_attr(module_path: str, attr_name: str):
                    return classes.setdefault((module_path, attr_name), mock.MagicMock(name=attr_name))

                importer.get_module_attribute.side_effect = get_attr
                msg = self._make_msg_data().get_ros_msg(lib_type, 0)

                if lib_type == ROSMsgLibType.RCLPY:
                    time_cls = classes[('rclpy.time', 'Time')]
                    time_cls.assert_called_once_with(seconds=1, nanoseconds=250000000)
                    self.assertIs(msg.header.stamp, time_cls.return_value.to_msg.return_value)
                else:
                    rospy = importer.get_module.return_value
                    importer.get_module.assert_called_once_with('rospy')
                    rospy.Time.assert_called_once_with(secs=1, nsecs=250000000)
                    self.assertIs(msg.header.stamp, rospy.Time.return_value)

                point_field = classes[('sensor_msgs.msg', 'PointField')]
                field_specs = []
                for c in point_field.call_args_list:
                    field_specs.append((c.kwargs['name'], c.kwargs['offset']))
                self.assertEqual(field_specs, [('x', 0), ('y', 4), ('z', 8), ('ring', 12), ('time', 16),
                                               ('intensity', 20)])
                self.assertEqual(point_field.call_args_list[3].kwargs['datatype'], point_field.UINT16)
                self.assertEqual(msg.header.frame_id, "lidar")
                self.assertEqual((msg.height, msg.width, msg.point_step, msg.row_step), (1, 2, 24, 48))
                self.assertFalse(msg.is_bigendian)
                self.assertFalse(msg.is_dense)
                self.assertEqual(msg.data, self._expected_bytes())

    def test_none_lib_type_with_channels_raises(self):
        """ Test NONE raises NotImplementedError once channels exist. """
        with self.assertRaises(NotImplementedError):
            self._make_msg_data().get_ros_msg(ROSMsgLibType.NONE, 0)


if __name__ == "__main__":
    unittest.main()
