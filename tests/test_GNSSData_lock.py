from decimal import Decimal
import numpy as np
import os
from pathlib import Path
from robotdataprocess.data_types.GNSSData import GNSSData
import tempfile
import test_GNSSData
import unittest


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestGNSSDataLock(unittest.TestCase):
    """ Locks GNSSData behaviour not covered by test_GNSSData. """

    def test_round_timestamps_keeps_per_point_arrays(self):
        """ round_timestamps rounds half-even and leaves lat/lon/alt, fix and sat untouched. """
        gnss = GNSSData('gps', [Decimal('1.25'), Decimal('1.35')],
                        [[Decimal('33.7756'), Decimal('-84.3963'), Decimal('290.5')],
                         [Decimal('33.7757'), Decimal('-84.3962'), Decimal('291')]],
                        GNSSData.AltitudeReference.ELLIPSOID, [GNSSData.FixType.THREE_D, GNSSData.FixType.DGPS],
                        [7, 9])
        gnss.round_timestamps(1)
        self.assertEqual([str(t) for t in gnss.timestamps], ['1.2', '1.4'])
        self.assertEqual(str(gnss.lat_lon_alt[1][1]), '-84.3962')
        self.assertEqual(list(gnss.fix), [GNSSData.FixType.THREE_D, GNSSData.FixType.DGPS])
        np.testing.assert_array_equal(gnss.sat, [7, 9])


    def test_from_gnsslogger_txt_missing_latitude_raises(self):
        """ An empty LatitudeDegrees value in a requested Fix row raises a ValueError naming it. """
        gps_row: str = 'Fix,GPS,,-84.39,257.0,0.44,14.0,212.7,1796313069000,2.06,53.0,464807093854298,22.0,0,,,,\n'
        with tempfile.TemporaryDirectory() as tmp_dir:
            txt_path = Path(tmp_dir) / 'missing_lat.txt'
            txt_path.write_text(test_GNSSData.TestGNSSData.FIX_HEADER + gps_row)
            with self.assertRaisesRegex(ValueError, "line 2 .*missing LatitudeDegrees"):
                GNSSData.from_gnsslogger_txt(txt_path, 'phone_gnss', 'GPS')


if __name__ == "__main__":
    unittest.main()
