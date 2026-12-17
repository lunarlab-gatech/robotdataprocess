import matplotlib
matplotlib.use('Agg')

from decimal import Decimal
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path
from robotdataprocess import CoordinateFrame
from robotdataprocess.data_types.Data import TransformType
from robotdataprocess.data_types.OdometryData import OdometryData
from robotdataprocess.data_types.PathData import PathData
from scipy.spatial.transform import Rotation as R
import tempfile
from typing import List
import unittest
import unittest.mock

TS_STRS = ['10.0', '10.5', '11.25']
POS_FLOATS = [[1.0, 2.0, 3.0], [2.0, -1.0, 0.5], [4.0, 0.0, -2.0]]
ORI_FLOATS = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.7071067811865476, 0.7071067811865476], [0.5, 0.5, 0.5, 0.5]]
ORI_FLOATS_STR = [['0.0', '0.0', '0.0', '1.0'], ['0.0', '0.0', '0.7071067811865476', '0.7071067811865476'],
                  ['0.5', '0.5', '0.5', '0.5']]


def make_lock_path(frame: CoordinateFrame = CoordinateFrame.NED) -> PathData:
    """ Builds the shared 3-pose path (asymmetric positions, identity/90deg-yaw/120deg-diagonal orientations). """
    timestamps: List[Decimal] = [Decimal(s) for s in TS_STRS]
    return PathData('world', timestamps, np.array(POS_FLOATS), np.array(ORI_FLOATS), frame)


def dec_rows(rows: List[List[str]]) -> np.ndarray:
    """ Converts nested lists of decimal strings into an object array of Decimals. """
    out: List[List[Decimal]] = []
    for row in rows:
        out.append([Decimal(s) for s in row])
    return np.array(out, dtype=object)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestPathDataLock(unittest.TestCase):
    """ Locks exact numeric behaviour of PathData manipulation, frame conversion and IO. """

    def assert_dec_equal(self, actual: np.ndarray, expected_rows: List[List[str]]) -> None:
        """ Asserts an object array equals the given decimal strings exactly (value and dtype). """
        self.assertEqual(actual.dtype, object)
        np.testing.assert_array_equal(actual, dec_rows(expected_rows))
        for row_a, row_e in zip(actual, expected_rows):
            for a, e in zip(row_a, row_e):
                self.assertIsInstance(a, Decimal)
                self.assertEqual(str(a), e)

    # ============================ __eq__ ============================

    def test_eq_position_and_orientation_shape_mismatch(self):
        """ __eq__ returns False when positions or orientations have a different shape. """
        p1 = make_lock_path()
        p2 = make_lock_path()
        p2.positions = p2.positions[:2]
        with unittest.mock.patch('builtins.print') as mock_print:
            self.assertFalse(p1 == p2)
        mock_print.assert_called_once_with("  [__eq__] positions shape: (3, 3) != (2, 3)")

        p3 = make_lock_path()
        p3.orientations = p3.orientations[:, :3]
        with unittest.mock.patch('builtins.print') as mock_print:
            self.assertFalse(p1 == p3)
        mock_print.assert_called_once_with("  [__eq__] orientations shape: (3, 4) != (3, 3)")

    def test_eq_first_diff_index_reported(self):
        """ __eq__ reports the first differing row index for same-shape arrays. """
        p1 = make_lock_path()
        p2 = make_lock_path()
        p2.positions[2, 1] = Decimal('7')
        with unittest.mock.patch('builtins.print') as mock_print:
            self.assertFalse(p1 == p2)
        self.assertIn("positions first diff at idx 2", mock_print.call_args[0][0])
        p3 = make_lock_path()
        p3.orientations[1, 0] = Decimal('0.1')
        with unittest.mock.patch('builtins.print') as mock_print:
            self.assertFalse(p1 == p3)
        self.assertIn("orientations first diff at idx 1", mock_print.call_args[0][0])

    # ============================ Cropping ============================

    def test_crop_data_inclusive_and_open_end(self):
        """ crop_data keeps [start, end] inclusive, and everything from start when end is None. """
        p = make_lock_path()
        p.crop_data(Decimal('10.5'), Decimal('11.25'))
        self.assert_dec_equal(p.timestamps.reshape(-1, 1), [['10.5'], ['11.25']])
        self.assert_dec_equal(p.positions, [['2.0', '-1.0', '0.5'], ['4.0', '0.0', '-2.0']])

        p = make_lock_path()
        p.crop_data(Decimal('10.5'))
        self.assert_dec_equal(p.timestamps.reshape(-1, 1), [['10.5'], ['11.25']])

        p = make_lock_path()
        p.crop_data(Decimal('10.0'), Decimal('10.5'))
        self.assert_dec_equal(p.timestamps.reshape(-1, 1), [['10.0'], ['10.5']])
        self.assert_dec_equal(p.orientations, [ORI_FLOATS_STR[0], ORI_FLOATS_STR[1]])

    # ============================ Interpolation ============================

    def test_interpolate_to_hz_exact(self):
        """ interpolate_to_hz output is locked bit-exactly, and matches hand-computed lerp/endpoints. """
        p = make_lock_path()
        p.interpolate_to_hz(2.0)

        # num_samples = ceil(1.25 s * 2 Hz) + 1 = 4, evenly spaced from first to last timestamp
        self.assert_dec_equal(p.timestamps.reshape(-1, 1),
                              [['10.0'], ['10.416666666666666'], ['10.833333333333334'], ['11.25']])
        self.assert_dec_equal(p.positions, [['1.0', '2.0', '3.0'],
                                            ['1.8333333333333321', '-0.49999999999999645', '0.9166666666666696'],
                                            ['2.88888888888889', '-0.5555555555555548', '-0.6111111111111132'],
                                            ['4.0', '0.0', '-2.0']])
        self.assert_dec_equal(p.orientations, [['0.0', '0.0', '0.0', '1.0'],
                                               ['0.0', '0.0', '0.60876142900872', '0.7933533402912357'],
                                               ['0.24184476264797564', '0.24184476264797564', '0.6644630243886746',
                                                '0.6644630243886746'],
                                               ['0.5000000000000001', '0.5000000000000001', '0.5', '0.5']])

        # Independent check: x at t=10+5/12 lies 5/6 of the way from 1.0 to 2.0
        self.assertAlmostEqual(float(p.positions[1][0]), 1.0 + 5.0 / 6.0, places=12)

        # Independent check: slerp from identity to 90deg yaw at fraction 5/6 is a 75deg yaw
        yaw_deg: float = R.from_quat(p.orientations[1].astype(float)).as_euler('xyz', degrees=True)[2]
        self.assertAlmostEqual(yaw_deg, 75.0, places=10)

    def test_interpolate_to_hz_non_positive_raises(self):
        """ interpolate_to_hz rejects zero and negative rates. """
        for hz in (0.0, -1.0):
            p = make_lock_path()
            with self.assertRaisesRegex(ValueError, "target_hz must be positive"):
                p.interpolate_to_hz(hz)

    def test_interpolate_to_hz_invalidates_odometry_cache(self):
        """ interpolate_to_hz clears OdometryData's cached ROS poses. """
        odom = make_lock_path().to_OdometryData('world', 'body')
        odom.poses = ['stale']
        odom.poses_rclpy = ['stale']
        odom.interpolate_to_hz(2.0)
        self.assertEqual(odom.poses, [])
        self.assertEqual(odom.poses_rclpy, [])

    # ============================ Frame conversions ============================

    def test_to_coordinate_frame_same_frame_is_noop(self):
        """ Converting into the current frame prints a message and leaves data untouched. """
        p = make_lock_path()
        with unittest.mock.patch('builtins.print') as mock_print:
            p.to_coordinate_frame(CoordinateFrame.NED)
        mock_print.assert_called_once_with("Data already in NED coordinate frame, returning...")
        self.assertEqual(p, make_lock_path())

    def test_to_coordinate_frame_change_of_basis_exact(self):
        """ NED -> FLU change of basis negates y/z of positions and conjugates orientations. """
        p = make_lock_path()
        p.to_coordinate_frame(CoordinateFrame.FLU)
        self.assertEqual(p.frame, CoordinateFrame.FLU)
        self.assert_dec_equal(p.positions, [['1.0', '-2.0', '-3.0'], ['2.0', '1.0', '-0.5'], ['4.0', '0.0', '2.0']])
        self.assert_dec_equal(p.orientations, [['0.0', '0.0', '0.0', '1.0'],
                                               ['0.0', '0.0', '-0.7071067811865476', '0.7071067811865476'],
                                               ['0.5', '-0.5', '-0.5', '0.5']])

    def test_to_coordinate_frame_rotation_exact(self):
        """ NED -> FLU as a ROTATION left-multiplies R_x(180) onto the orientations. """
        p = make_lock_path()
        p.to_coordinate_frame(CoordinateFrame.FLU, TransformType.ROTATION)
        self.assertEqual(p.frame, CoordinateFrame.FLU)
        self.assert_dec_equal(p.positions, [['1.0', '-2.0', '-3.0'], ['2.0', '1.0', '-0.5'], ['4.0', '0.0', '2.0']])
        self.assert_dec_equal(p.orientations, [['1.0', '0.0', '0.0', '0.0'],
                                               ['0.7071067811865476', '-0.7071067811865476', '0.0', '0.0'],
                                               ['0.5', '-0.5', '0.5', '-0.5']])

        # Independent check: rotation result equals R_x(180) * q for the diagonal quaternion
        expected: np.ndarray = (R.from_euler('x', 180, degrees=True) * R.from_quat(ORI_FLOATS[2])).as_matrix()
        np.testing.assert_allclose(R.from_quat(p.orientations[2].astype(float)).as_matrix(), expected, atol=1e-12)

    def test_to_coordinate_frame_flu_to_enu_not_self_inverse(self):
        """ FLU -> ENU (a rotation that is not its own inverse) maps forward x onto north y in both modes. """
        expected_pos: List[List[str]] = [['-2.0', '1.0', '3.0'], ['1.0', '2.0', '0.5'], ['0.0', '4.0', '-2.0']]
        p = make_lock_path(CoordinateFrame.FLU)
        p.to_coordinate_frame(CoordinateFrame.ENU, TransformType.ROTATION)
        self.assertEqual(p.frame, CoordinateFrame.ENU)
        self.assert_dec_equal(p.positions, expected_pos)
        self.assert_dec_equal(p.orientations, [['0.0', '0.0', '0.7071067811865476', '0.7071067811865476'],
                                               ['0.0', '0.0', '1.0', '0.0'],
                                               ['0.0', '0.7071067811865476', '0.7071067811865476', '0.0']])

        p = make_lock_path(CoordinateFrame.FLU)
        p.to_coordinate_frame(CoordinateFrame.ENU)
        self.assert_dec_equal(p.positions, expected_pos)
        self.assert_dec_equal(p.orientations, [['0.0', '0.0', '0.0', '1.0'],
                                               ['0.0', '0.0', '0.7071067811865476', '0.7071067811865476'],
                                               ['-0.5', '0.5', '0.5', '0.5']])

    def test_make_start_and_end_times_match_does_not_mutate_inputs(self):
        """ Padding happens on copies: gt starting earlier and ending later pads est, inputs stay unchanged. """
        est = make_lock_path()
        gt = PathData('world', [Decimal('9.0'), Decimal('12.0')], np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]]),
                      np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]), CoordinateFrame.NED)
        est_out, gt_out = PathData.make_start_and_end_times_match([est], [gt])
        self.assertEqual(est, make_lock_path())
        self.assertEqual([str(t) for t in gt.timestamps], ['9.0', '12.0'])
        self.assertEqual([str(t) for t in est_out[0].timestamps], ['9.0', '10.0', '10.5', '11.25', '12.0'])
        self.assertEqual([str(v) for v in est_out[0].positions[0]], ['1.0', '2.0', '3.0'])
        self.assertEqual([str(v) for v in est_out[0].positions[-1]], ['4.0', '0.0', '-2.0'])
        self.assertEqual(gt_out[0], gt)

    def test_redefine_local_axes_exact(self):
        """ redefine_local_axes right-multiplies orientations and leaves positions and frame unchanged. """
        p = make_lock_path()
        p.redefine_local_axes(CoordinateFrame.FLU, CoordinateFrame.RDF)
        self.assertEqual(p.frame, CoordinateFrame.NED)
        self.assert_dec_equal(p.positions, [['1.0', '2.0', '3.0'], ['2.0', '-1.0', '0.5'], ['4.0', '0.0', '-2.0']])
        self.assert_dec_equal(p.orientations, [['0.5', '-0.5', '0.5', '-0.5'],
                                               ['0.7071067811865476', '0.0', '0.0', '-0.7071067811865476'],
                                               ['0.5', '-0.5', '-0.5', '-0.5']])

        # Independent check: body x of new axes (RDF right) maps to the old FLU -y axis
        body_x_world: np.ndarray = R.from_quat(p.orientations[0].astype(float)).apply([1.0, 0.0, 0.0])
        np.testing.assert_allclose(body_x_world, [0.0, -1.0, 0.0], atol=1e-12)

    def test_apply_transformation_left_and_right_side_exact(self):
        """ Left (H @ T) and right (T @ H) application differ; results are float arrays (not Decimal). """
        H: np.ndarray = np.eye(4)
        H[:3, :3] = R.from_euler('z', 90, degrees=True).as_matrix()
        H[:3, 3] = [10, 20, 30]

        p = make_lock_path()
        p.apply_transformation_left_side(H)
        # NOTE: locks current behaviour; suspected bug: positions/orientations are left as float64, not Decimal
        self.assertEqual(p.positions.dtype, np.float64)
        self.assertEqual(p.orientations.dtype, np.float64)
        np.testing.assert_array_equal(p.positions, [[8.0, 21.0, 33.0], [11.0, 22.0, 30.5], [10.0, 24.0, 28.0]])
        np.testing.assert_array_equal(p.orientations,
                                      [[0.0, 0.0, 0.7071067811865475, 0.7071067811865477],
                                       [0.0, 0.0, 1.0, 1.1102230246251568e-16],
                                       [7.850462293418875e-17, 0.7071067811865475, 0.7071067811865475,
                                        7.850462293418875e-17]])

        p = make_lock_path()
        p.apply_transformation_right_side(H)
        self.assertEqual(p.positions.dtype, np.float64)
        np.testing.assert_array_equal(p.positions, [[11.0, 22.0, 33.0],
                                                    [-18.000000000000004, 9.000000000000002, 30.500000000000007],
                                                    [34.0, 10.0, 18.0]])
        np.testing.assert_array_equal(p.orientations,
                                      [[0.0, 0.0, 0.7071067811865475, 0.7071067811865477],
                                       [0.0, 0.0, 1.0, 1.1102230246251568e-16],
                                       [0.7071067811865475, 7.850462293418875e-17, 0.7071067811865475,
                                        7.850462293418875e-17]])

    def test_shift_position_uses_binary_float_decimals(self):
        """ shift_position converts float shifts with Decimal(float), so 0.1 carries its binary expansion. """
        p = make_lock_path()
        p.shift_position(0.1, -2, 3.5)
        self.assert_dec_equal(p.positions, [['1.100000000000000005551115123', '0.0', '6.5'],
                                            ['2.100000000000000005551115123', '-3.0', '4.0'],
                                            ['4.100000000000000005551115123', '-2.0', '1.5']])

        # Independent check: identical to Decimal arithmetic with Decimal(0.1)
        self.assertEqual(p.positions[0][0], Decimal('1.0') + Decimal(0.1))

    def test_shift_to_start_at_identity_exact(self):
        """ shift_to_start_at_identity re-expresses every pose relative to the first, and sets frame NONE. """
        p = make_lock_path()
        p.shift_to_start_at_identity()
        self.assertEqual(p.frame, CoordinateFrame.NONE)
        self.assert_dec_equal(p.positions, [['0.0', '0.0', '0.0'], ['1.0', '-3.0', '-2.5'], ['3.0', '-2.0', '-5.0']])
        self.assert_dec_equal(p.orientations, [['0.0', '0.0', '0.0', '1.0'],
                                               ['0.0', '0.0', '0.7071067811865475', '0.7071067811865477'],
                                               ['0.5', '0.5', '0.5', '0.5']])

    # ============================ File IO ============================

    def test_to_csv_exact_bytes_with_and_without_header(self):
        """ to_csv writes str(Decimal) values in t,x,y,z,qw,qx,qy,qz order with CRLF line endings. """
        p = make_lock_path()
        rows: bytes = (b'10.0,1.0,2.0,3.0,1.0,0.0,0.0,0.0\r\n'
                       b'10.5,2.0,-1.0,0.5,0.7071067811865476,0.0,0.0,0.7071067811865476\r\n'
                       b'11.25,4.0,0.0,-2.0,0.5,0.5,0.5,0.5\r\n')
        with tempfile.TemporaryDirectory() as tmp_dir:
            with_header = Path(tmp_dir) / 'with_header.csv'
            p.to_csv(with_header)
            self.assertEqual(with_header.read_bytes(), b'timestamp,x,y,z,qw,qx,qy,qz\r\n' + rows)

            no_header = Path(tmp_dir) / 'no_header.csv'
            p.to_csv(no_header, write_header=False)
            self.assertEqual(no_header.read_bytes(), rows)

            # Round trips back to an equal PathData
            self.assertEqual(PathData.from_csv(with_header, 'world', CoordinateFrame.NED, True), p)
            self.assertEqual(PathData.from_csv(no_header, 'world', CoordinateFrame.NED, False), p)

    def test_to_txt_file_and_to_tum_exact_text(self):
        """ to_txt_file uses default (t x y z qw qx qy qz) order; to_tum uses (t x y z qx qy qz qw). """
        p = make_lock_path()
        with tempfile.TemporaryDirectory() as tmp_dir:
            txt_path = Path(tmp_dir) / 'out.txt'
            p.to_txt_file(txt_path)
            self.assertEqual(txt_path.read_text(),
                             '10.0 1.0 2.0 3.0 1.0 0.0 0.0 0.0\n'
                             '10.5 2.0 -1.0 0.5 0.7071067811865476 0.0 0.0 0.7071067811865476\n'
                             '11.25 4.0 0.0 -2.0 0.5 0.5 0.5 0.5\n')
            tum_path = Path(tmp_dir) / 'out.tum'
            p.to_tum(tum_path)
            self.assertEqual(tum_path.read_text(),
                             '10.0 1.0 2.0 3.0 0.0 0.0 0.0 1.0\n'
                             '10.5 2.0 -1.0 0.5 0.0 0.0 0.7071067811865476 0.7071067811865476\n'
                             '11.25 4.0 0.0 -2.0 0.5 0.5 0.5 0.5\n')
            self.assertEqual(PathData.from_tum(tum_path, 'world', CoordinateFrame.NED), p)

    def test_from_csv_reorder_data_with_separator_and_ns(self):
        """ from_csv sorts unsorted rows when reorder_data is set, honours separator and ts_in_ns. """
        csv_text: str = ("t;x;y;z;qw;qx;qy;qz\n"
                         "3500000000;7;8;9;1;0;0;0\n"
                         "1250000000;1;2;3;0.5;0.5;0.5;0.5\n"
                         "2000000000;4;5;6;0;1;0;0\n")
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / 'unsorted.csv'
            csv_path.write_text(csv_text)
            with unittest.mock.patch('builtins.print') as mock_print:
                p = PathData.from_csv(csv_path, 'w', CoordinateFrame.FLU, True, separator=';', ts_in_ns=True,
                                      reorder_data=True)
            mock_print.assert_any_call("Warning: This code is not tested yet!")
            np.testing.assert_array_equal(p.timestamps, [Decimal('1.25'), Decimal('2'), Decimal('3.5')])
            self.assert_dec_equal(p.positions, [['1', '2', '3'], ['4', '5', '6'], ['7', '8', '9']])

            # Columns are read as floats when any row has a fraction, so qx/qw keep a trailing '.0'
            self.assert_dec_equal(p.orientations, [['0.5', '0.5', '0.5', '0.5'], ['1.0', '0.0', '0.0', '0.0'],
                                                   ['0.0', '0.0', '0.0', '1.0']])

            # Without reorder_data the file order is kept (and the timestamp warning is printed)
            with unittest.mock.patch('builtins.print'):
                p_unsorted = PathData.from_csv(csv_path, 'w', CoordinateFrame.FLU, True, separator=';',
                                               ts_in_ns=True)
            np.testing.assert_array_equal(p_unsorted.timestamps, [Decimal('3.5'), Decimal('1.25'), Decimal('2')])

    def test_from_g2o_skips_blank_comment_edge_and_other_robot_lines(self):
        """ from_g2o ignores blank/comment/EDGE lines and other robots, sorting vertices by keyframe index. """
        key_a5: int = (ord('a') << 56) + 5
        key_a2: int = (ord('a') << 56) + 2
        key_b2: int = (ord('b') << 56) + 2
        g2o_text: str = ("# comment line\n"
                         "\n"
                         f"VERTEX_SE3:QUAT {key_a5} 1.5 -2.25 3 0 0 0.6 0.8\n"
                         f"EDGE_SE3:QUAT {key_a2} {key_a5} 0 0 0 0 0 0 1\n"
                         f"VERTEX_SE3:QUAT {key_b2} 9 9 9 0 0 0 1\n"
                         f"VERTEX_SE3:QUAT {key_a2} 0.1 0.2 0.3 0.6 0 0 0.8\n")
        time_text: str = "0 2 1000000001\n\n1 2 7000000000\n0 5 2500000000 ignored\n"
        with tempfile.TemporaryDirectory() as tmp_dir:
            g2o_path = Path(tmp_dir) / 'graph.g2o'
            g2o_path.write_text(g2o_text)
            time_path = Path(tmp_dir) / 'times.txt'
            time_path.write_text(time_text)

            p = PathData.from_g2o(g2o_path, time_path, 'a', 'map', CoordinateFrame.FLU)
            np.testing.assert_array_equal(p.timestamps, [Decimal('1.000000001'), Decimal('2.5')])
            self.assert_dec_equal(p.positions, [['0.1', '0.2', '0.3'], ['1.5', '-2.25', '3.0']])
            self.assert_dec_equal(p.orientations, [['0.6', '0.0', '0.0', '0.8'], ['0.0', '0.0', '0.6', '0.8']])

            # Same data through OdometryData keeps the child frame
            odom = OdometryData.from_g2o(g2o_path, time_path, 'robot_a', 'map', 'body', CoordinateFrame.FLU,
                                         names_override={'a': 'robot_a'})
            self.assertEqual(odom.child_frame_id, 'body')
            np.testing.assert_array_equal(odom.positions, p.positions)

            with self.assertRaisesRegex(ValueError, "No data found for robot 'c'"):
                PathData.from_g2o(g2o_path, time_path, 'c', 'map', CoordinateFrame.FLU)

    # ============================ Visualization ============================

    def test_visualize_2D_only_type1_fonts_with_latex_available(self):
        """ With a latex binary found, text created inside visualize_2D uses usetex and rcParams are restored. """
        p = make_lock_path(CoordinateFrame.FLU)
        fig, ax = plt.subplots()
        try:
            with unittest.mock.patch('shutil.which', return_value='/usr/bin/latex') as mock_which:
                axs = PathData.visualize_2D([p], [False], ['#FF0000'], ['A'], ax=ax, only_type1_fonts=True)
            mock_which.assert_called_once_with("latex")
            self.assertIs(axs, ax)
            # Only text created inside the call is typeset; the axis labels pre-date it on an external ax
            legend_texts = axs.get_legend().get_texts()
            self.assertEqual([t.get_text() for t in legend_texts], ['A (Est.)'])
            self.assertTrue(all(t.get_usetex() for t in legend_texts))
            self.assertFalse(axs.xaxis.label.get_usetex())
            self.assertFalse(plt.rcParams["text.usetex"])
        finally:
            plt.close(fig)

    def test_visualize_2D_video_grid_border_and_generator_args(self):
        """ visualize_2D_video forwards exact timestamps/positions/colours to VideoGenerator. """
        p1 = make_lock_path(CoordinateFrame.FLU)
        p2 = PathData('r2', [Decimal('0.5'), Decimal('1.5')], np.array([[0.0, 1.0, 0.0], [2.0, 1.0, 0.0]]),
                      np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]), CoordinateFrame.FLU)
        with unittest.mock.patch('robotdataprocess.data_types.PathData.VideoGenerator') as mock_gen:
            PathData.visualize_2D_video([p1, p2], ['#FF0000', '#0000FF'], ['A', 'B'], video_duration_sec=2.0,
                                        fps=5, save_path='/nonexistent/out.mp4', show_grid=True, no_border=True,
                                        legend=False, title='T', frame_width_px=320)
        args, kwargs = mock_gen.call_args
        background, fps, xlim, ylim = args
        self.assertEqual(background.shape[1], 320)
        self.assertEqual(background.shape[2], 3)
        self.assertEqual(background.shape[0], int(round(320 * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0]))))
        self.assertEqual(fps, 5)
        self.assertEqual(kwargs['save_path'], '/nonexistent/out.mp4')
        self.assertEqual(kwargs['dot_radius_px'], 8.0)
        self.assertEqual(kwargs['fade_trail_decay'], 0.80)

        gen_args, gen_kwargs = mock_gen.return_value.generate_traj_video_overlaid_on_env.call_args
        timestamps_list, xy_list, colors_bgr, duration = gen_args
        np.testing.assert_array_equal(timestamps_list[0], [10.0, 10.5, 11.25])
        np.testing.assert_array_equal(timestamps_list[1], [0.5, 1.5])
        np.testing.assert_array_equal(xy_list[0], [[1.0, 2.0], [2.0, -1.0], [4.0, 0.0]])
        np.testing.assert_array_equal(xy_list[1], [[0.0, 1.0], [2.0, 1.0]])
        self.assertEqual(len(colors_bgr), 2)
        self.assertEqual(duration, 2.0)
        self.assertIsNone(gen_kwargs['names'])
        self.assertEqual(gen_kwargs['title'], 'T')

    @unittest.mock.patch('robotdataprocess.data_types.PathData.plt')
    def test_visualize_3D_list_axes_params_per_path(self, mock_plt):
        """ visualize_3D uses each path's own axes_length/axes_interval when lists are given. """
        mock_fig = unittest.mock.MagicMock()
        mock_ax = unittest.mock.MagicMock()
        mock_plt.figure.return_value = mock_fig
        mock_fig.add_subplot.return_value = mock_ax

        p1 = make_lock_path(CoordinateFrame.FLU)
        p2 = make_lock_path(CoordinateFrame.FLU)
        p1.visualize_3D([p2], ['a', 'b'], axes_length=[0.5, 2.0], axes_interval=[1, 2])

        # Path 1: every pose (3) x 3 axes; path 2: poses 0 and 2 x 3 axes
        lengths: List[float] = []
        for call in mock_ax.quiver.call_args_list:
            lengths.append(call.kwargs['length'])
        self.assertEqual(lengths, [0.5] * 9 + [2.0] * 6)
        mock_plt.show.assert_called_once()

        with self.assertRaisesRegex(ValueError, "axes_interval is a list"):
            p1.visualize_3D([p2], ['a', 'b'], axes_interval=[1])


if __name__ == "__main__":
    unittest.main()
