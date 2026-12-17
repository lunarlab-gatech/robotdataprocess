from decimal import Decimal
import numpy as np
from pathlib import Path
from robotdataprocess import CoordinateFrame
from robotdataprocess.data_types.PathData import PathData
from scipy.spatial.transform import Rotation as R
import tempfile
from typing import Any, List
import unittest

START: Decimal = Decimal('1797284865.688')
XCP: str = ('<Cameras><Camera>'
            '<Calibration END_TIME="2026-12-14 13:36:03.005 ST" START_TIME="2026-12-14 13:34:33.084 ST"/>'
            '<Capture END_TIME="2026-12-14 16:47:45.728 ST" START_TIME="2026-12-14 16:47:45.688 ST"/>'
            '</Camera></Cameras>')
VICON_HEADER: str = ("\ufeffObjects\n100\n,,Global Angle Lunar_Go2:Lunar_Go2,,,,,,\n"
                     "Frame,Sub Frame,RX,RY,RZ,TX,TY,TZ\n,,rad,rad,rad,mm,mm,mm\n")


def quat_strs(rotvec: List[float]) -> List[str]:
    """ The x, y, z, w quaternion of a rotation vector, as the decimal strings from_csv stores. """
    return [str(v) for v in R.from_rotvec(rotvec).as_quat()]


class TestFromCsvOptions(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, text: str, name: str = 'path.csv') -> Path:
        """ Writes text to a file in this test's temporary directory. """
        path = Path(self.tmp.name) / name
        path.write_text(text, encoding='utf-8')
        return path

    def load(self, text: str, **kwargs: Any) -> PathData:
        """ from_csv on text, with no header unless asked. """
        kwargs.setdefault('header_included', False)
        return PathData.from_csv(self.write(text), 'world', CoordinateFrame.FLU, **kwargs)

    def assert_dec(self, actual: np.ndarray, expected: List[Any]) -> None:
        """ Asserts an object array holds exactly these decimals. """
        self.assertEqual(actual.dtype, object)
        np.testing.assert_array_equal(actual, np.array([[Decimal(str(v)) for v in row] for row in expected]
                                                       if isinstance(expected[0], list)
                                                       else [Decimal(str(v)) for v in expected], dtype=object))

    def test_skip_rows_drops_lines_before_the_header(self):
        """ The skipped lines are neither the header nor data: the first row after the header is kept. """
        p = self.load("junk line\n2\nt,x,y,z,qw,qx,qy,qz\n1.5,1,2,3,1,0,0,0\n2.5,4,5,6,1,0,0,0\n",
                      header_included=True, skip_rows=2)
        self.assert_dec(p.timestamps, ['1.5', '2.5'])
        self.assert_dec(p.positions, [['1', '2', '3'], ['4', '5', '6']])

    def test_positions_in_mm_become_metres(self):
        """ Positions are divided by exactly 1000; timestamps and orientations are untouched. """
        p = self.load("7.0,1500.0,-250.5,0.0,1.0,0.0,0.0,0.0\n", positions_in_mm=True)
        self.assert_dec(p.positions, [['1.5', '-0.2505', '0']])
        self.assert_dec(p.timestamps, ['7.0'])
        self.assert_dec(p.orientations, [['0.0', '0.0', '0.0', '1.0']])

    def test_rotation_as_rotvec_reads_rotation_vectors(self):
        """ Rotation vectors (not Euler angles), from the columns column_to_data names, become xyzw quaternions. """
        rotvecs: List[List[float]] = [[0.3, -0.2, 0.5], [0.0, 0.0, 1.5707963267948966], [0.0, 0.0, 0.0]]
        rows: str = "".join(f"{t},{r[0]},{r[1]},{r[2]},10,20,30\n" for t, r in zip([1, 2, 3], rotvecs))
        p = self.load(rows, rotation_as_rotvec=True, column_to_data=[0, 4, 5, 6, 1, 2, 3])
        self.assert_dec(p.orientations, [quat_strs(r) for r in rotvecs])
        self.assert_dec(p.positions, [['10', '20', '30']] * 3)
        self.assertFalse(np.allclose(R.from_euler('xyz', rotvecs[0]).as_quat(), R.from_rotvec(rotvecs[0]).as_quat()))

    def test_rotation_as_rotvec_defaults_to_seven_columns_in_order(self):
        """ Without column_to_data the columns are t, x, y, z, rx, ry, rz. """
        p = self.load("1,10,20,30,0.3,-0.2,0.5\n", rotation_as_rotvec=True)
        self.assert_dec(p.positions, [['10', '20', '30']])
        self.assert_dec(p.orientations, [quat_strs([0.3, -0.2, 0.5])])

    def test_an_unwrapped_rotation_vector_is_the_same_rotation(self):
        """ A rotation vector past pi (Tracker's unwrapping) is the same rotation as its wrapped value. """
        p = self.load(f"1,0,0,0,0.0,0.0,-6.166\n2,0,0,0,0.0,0.0,{-6.166 + 2 * np.pi}\n", rotation_as_rotvec=True)
        q = p.orientations.astype(float)
        self.assertAlmostEqual((R.from_quat(q[0]) * R.from_quat(q[1]).inv()).magnitude(), 0.0, places=9)

    def test_frame_numbers_become_times(self):
        """ Each time is start_time plus frame / frame_rate, from the frame column, not the row index. """
        p = self.load("1,0,0,0,1,0,0,0\n2,0,0,0,1,0,0,0\n4,0,0,0,1,0,0,0\n",
                      frame_rate=Decimal('100'), start_time=START)
        self.assert_dec(p.timestamps, [START + Decimal('0.01'), START + Decimal('0.02'), START + Decimal('0.04')])

    def test_end_time_must_match_the_last_frame_within_one_frame(self):
        """ The last frame's time may differ from end_time by at most one frame period, either way. """
        rows: str = "1,0,0,0,1,0,0,0\n4,0,0,0,1,0,0,0\n"
        for end in ('0.04', '0.05', '0.03', '0.045'):
            with self.subTest(end=end):
                p = self.load(rows, frame_rate=Decimal('100'), start_time=START, end_time=START + Decimal(end))
                self.assertEqual(p.timestamps[-1], START + Decimal('0.04'))
        for end in ('0.0501', '0.0299', '0.5'):
            with self.subTest(end=end), self.assertRaisesRegex(ValueError, "end_time"):
                self.load(rows, frame_rate=Decimal('100'), start_time=START, end_time=START + Decimal(end))

    def test_frame_options_need_frame_rate_and_start_time_together(self):
        """ frame_rate, start_time and end_time only make sense with frame numbers, so a partial set is an error. """
        rows: str = "1,0,0,0,1,0,0,0\n"
        for kwargs in ({'frame_rate': Decimal('100')}, {'start_time': START},
                       {'end_time': START}, {'frame_rate': Decimal('100'), 'end_time': START}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "frame_rate and start_time"):
                self.load(rows, **kwargs)
        with self.assertRaisesRegex(ValueError, "ts_in_ns"):
            self.load(rows, frame_rate=Decimal('100'), start_time=START, ts_in_ns=True)

    def test_skip_blank_rows_drops_rows_without_a_pose(self):
        """ Rows whose pose fields are empty are dropped when asked, and kept (as NaN) by default as before. """
        rows: str = "1,1,2,3,1,0,0,0\n2,,,,,,,\n3,4,5,6,1,0,0,0\n"
        p = self.load(rows, skip_blank_rows=True)
        self.assert_dec(p.timestamps, ['1', '3'])
        self.assert_dec(p.positions, [['1.0', '2.0', '3.0'], ['4.0', '5.0', '6.0']])
        kept = self.load(rows)
        self.assertEqual(len(kept.timestamps), 3)
        self.assertTrue(kept.positions[1][0].is_nan())

    def test_end_time_checks_the_last_frame_even_if_it_is_blank(self):
        """ end_time is when the last frame was captured, tracked or not, so a trailing blank frame still counts. """
        rows: str = "1,1,2,3,1,0,0,0\n9,,,,,,,\n"
        p = self.load(rows, skip_blank_rows=True, frame_rate=Decimal('100'), start_time=START,
                      end_time=START + Decimal('0.09'))
        self.assert_dec(p.timestamps, [START + Decimal('0.01')])

    def test_column_to_data_length_must_match_the_rotation_format(self):
        """ Eight columns hold a quaternion, seven a rotation vector; the other length is an error. """
        with self.assertRaisesRegex(ValueError, "7"):
            self.load("1,0,0,0,0,0,0\n", rotation_as_rotvec=True, column_to_data=list(range(8)))
        with self.assertRaisesRegex(ValueError, "8"):
            self.load("1,0,0,0,1,0,0,0\n", column_to_data=list(range(7)))


class TestFromViconTrackerCsv(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.xcp = Path(self.tmp.name) / 'run.xcp'
        self.xcp.write_text(XCP)

    def load(self, text: str) -> PathData:
        """ from_vicon_tracker_csv on text, paired with this test's .xcp, at UTC-5. """
        csv_path = Path(self.tmp.name) / 'run.csv'
        csv_path.write_text(text, encoding='utf-8')
        return PathData.from_vicon_tracker_csv(csv_path, self.xcp, 'vicon', CoordinateFrame.FLU, utc_offset_h=-5)

    def test_reads_an_export_like_trackers(self):
        """ Header and blank frames skipped, mm to m, rotation vectors to quaternions, frames to UTC times. """
        p = self.load(VICON_HEADER + "1,0,0.0,0.0,1.305406,80.172508,7816.509766,447.853912\n"
                      "2,0,,,,,,\n"
                      "4,0,0.281971,0.412261,-6.166474,361.906769,249.766907,153.548340\n")
        self.assert_dec(p.timestamps, [START + Decimal('0.01'), START + Decimal('0.04')])
        self.assert_dec(p.positions, [['0.080172508', '7.816509766', '0.447853912'],
                                      ['0.361906769', '0.249766907', '0.15354834']])
        self.assert_dec(p.orientations, [quat_strs([0.0, 0.0, 1.305406]),
                                         quat_strs([0.281971, 0.412261, -6.166474])])
        self.assertEqual(p.frame_id, 'vicon')

    def test_frame_rate_comes_from_the_export(self):
        """ The second line is the frame rate: at 50 Hz frame 2 is 0.04 s after the start, matching the .xcp end. """
        p = self.load(VICON_HEADER.replace("\n100\n", "\n50\n") + "1,0,0,0,0,0,0,0\n2,0,0,0,0,0,0,0\n")
        self.assert_dec(p.timestamps, [START + Decimal('0.02'), START + Decimal('0.04')])

    def test_an_export_paired_with_the_wrong_xcp_raises(self):
        """ An export much longer than its .xcp's capture is not that capture. """
        with self.assertRaisesRegex(ValueError, "end_time"):
            self.load(VICON_HEADER + "1,0,0,0,0,0,0,0\n400,0,0,0,0,0,0,0\n")

    def test_an_export_in_another_format_raises(self):
        """ Degrees, quaternions or a second object change the column or unit lines, which are checked. """
        for old, new in ((",,rad,rad,rad,", ",,deg,deg,deg,"), ("RX,RY,RZ,TX", "RW,RX,RY,RZ,TX")):
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, "Tracker"):
                self.load(VICON_HEADER.replace(old, new) + "1,0,0,0,0,0,0,0\n")

    assert_dec = TestFromCsvOptions.assert_dec


if __name__ == "__main__":
    unittest.main()
