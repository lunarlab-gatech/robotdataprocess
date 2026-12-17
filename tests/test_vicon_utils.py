from decimal import Decimal
from pathlib import Path
from robotdataprocess.utils.vicon_utils import read_vicon_capture_times
import tempfile
import unittest

CALIBRATION: str = ('<Calibration END_TIME="2026-12-14 13:36:03.005 ST" START_TIME="2026-12-14 13:34:33.084 ST" '
                    'TYPE="WandWave"/>')


def capture(start: str = "2026-12-14 16:47:45.688 ST", end: str = "2026-12-14 16:55:29.330 ST") -> str:
    """ One camera's Capture element, as Tracker writes it into a .xcp. """
    return f'<Capture END_TEMP="0" END_TIME="{end}" ID="1d95" START_TEMP="0" START_TIME="{start}"/>'


def xcp(*cameras: str) -> str:
    """ A minimal .xcp: each camera holds the calibration first, then its capture. """
    return "<Cameras>" + "".join(f"<Camera>{CALIBRATION}{c}</Camera>" for c in cameras) + "</Cameras>"


class TestReadViconCaptureTimes(unittest.TestCase):

    def read(self, text: str, utc_offset_h: int = -5) -> tuple[Decimal, Decimal]:
        """ Writes text to a temporary .xcp and reads its capture times. """
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / 'run.xcp'
            path.write_text(text)
            return read_vicon_capture_times(path, utc_offset_h)

    def test_reads_the_capture_times_not_the_calibration_times(self):
        """ The capture's start and end in UTC, exact to the millisecond; the calibration's earlier times ignored. """
        start, end = self.read(xcp(capture(), capture()))
        self.assertEqual(start, Decimal('1797284865.688'))
        self.assertEqual(end, Decimal('1797285329.330'))
        self.assertIsInstance(start, Decimal)

    def test_applies_the_utc_offset(self):
        """ The times are the VICON PC's local standard time: UTC is local minus the offset. """
        start, _ = self.read(xcp(capture()), utc_offset_h=0)
        self.assertEqual(start, Decimal('1797266865.688'))
        start, _ = self.read(xcp(capture()), utc_offset_h=2)
        self.assertEqual(start, Decimal('1797266865.688') - 7200)

    def test_without_a_capture_raises(self):
        """ A .xcp from before any capture has nothing to read. """
        with self.assertRaisesRegex(ValueError, "no Capture"):
            self.read(f"<Cameras><Camera>{CALIBRATION}</Camera></Cameras>")

    def test_cameras_that_disagree_raise(self):
        """ Every camera records the same capture; two different spans mean the file is not one capture. """
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.read(xcp(capture(), capture(start="2026-12-14 16:47:45.689 ST")))

    def test_a_time_not_in_standard_time_raises(self):
        """ Only Tracker's 'YYYY-MM-DD hh:mm:ss.fff ST' form is read; anything else (e.g. DT) is not guessed. """
        for bad in ("2026-12-14 16:47:45.688 DT", "2026-12-14T16:47:45.688 ST", "16:47:45.688 ST"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "ST"):
                self.read(xcp(capture(start=bad)))


if __name__ == "__main__":
    unittest.main()
