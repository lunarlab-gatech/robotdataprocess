from decimal import Decimal
import os
from robotdataprocess.utils import time_utils
from rosbags.typesys import get_typestore, Stores
import time
from types import SimpleNamespace
import unittest

@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestIso8601UtcToDecimal(unittest.TestCase):

    def setUp(self):
        """ Uses a non-UTC local timezone so times parsed as local time would be shifted. """
        original_tz = os.environ.get('TZ')
        def restore() -> None:
            if original_tz is None:
                os.environ.pop('TZ', None)
            else:
                os.environ['TZ'] = original_tz
            time.tzset()
        self.addCleanup(restore)
        os.environ['TZ'] = 'America/New_York'
        time.tzset()

    def test_valid_times(self):
        """ Test that UTC times convert to exact Unix epoch seconds, keeping every fractional digit. """
        cases = [("2024-03-10T00:00:00Z", "1710028800"),
                 ("2024-03-10T00:00:00.25Z", "1710028800.25"),
                 ("1999-12-31T23:59:59.5Z", "946684799.5"),
                 ("2000-01-01T00:00:00.123456789Z", "946684800.123456789"),
                 ("1970-01-01T00:00:00Z", "0"),
                 ("1969-12-31T23:59:59.5Z", "-0.5"),
                 ("2024-02-29T12:00:00Z", "1709208000"),
                 ("  2024-03-10T00:00:00Z\n", "1710028800")]
        for time_str, expected in cases:
            with self.subTest(time_str=time_str):
                result = time_utils.iso8601_utc_to_decimal(time_str)
                self.assertIsInstance(result, Decimal)
                self.assertEqual(result, Decimal(expected))
                self.assertEqual(str(result), expected)

    def test_invalid_times_raise(self):
        """ Test that non-UTC, malformed, and impossible times raise a ValueError. """
        cases = ["2024-03-10T00:00:00+02:00", "2024-03-10T00:00:00-05:00", "2024-03-10T00:00:00",
                 "2024-03-10T00:00:00z", "2024-03-10", "", "not a time", "2024-02-30T00:00:00Z"]
        for time_str in cases:
            with self.subTest(time_str=time_str):
                with self.assertRaises(ValueError):
                    time_utils.iso8601_utc_to_decimal(time_str)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestRosStampConversions(unittest.TestCase):

    def setUp(self):
        """ Builds stamps the way ROS1 and ROS2 bags deserialize them, plus a plain object with the same fields. """
        self.stamp_types: dict = {
            'ros2': get_typestore(Stores.ROS2_HUMBLE).types['builtin_interfaces/msg/Time'],
            'ros1': get_typestore(Stores.ROS1_NOETIC).types['builtin_interfaces/msg/Time'],
            'plain': lambda sec, nanosec: SimpleNamespace(sec=sec, nanosec=nanosec)}

    def test_ros_stamp_to_ns_is_exact(self):
        """ Integer nanoseconds, exact at epoch scale, with sec and nanosec in their places and negative sec allowed. """
        cases = [((0, 0), 0), ((0, 999_999_999), 999_999_999), ((7, 0), 7_000_000_000),
                 ((1_700_000_000, 123_456_789), 1_700_000_000_123_456_789), ((-1, 500_000_000), -500_000_000)]
        for kind, make in self.stamp_types.items():
            for (sec, nanosec), expected in cases:
                with self.subTest(kind=kind, sec=sec, nanosec=nanosec):
                    result = time_utils.ros_stamp_to_ns(make(sec=sec, nanosec=nanosec))
                    self.assertIs(type(result), int)
                    self.assertEqual(result, expected)

    def test_ros_stamp_to_sec_is_correctly_rounded(self):
        """ The float nearest the exact time; at (13, 650310277) sec + nanosec * 1e-9 is one ulp low. """
        cases = [((0, 0), 0.0), ((0, 999_999_999), 0.999999999), ((13, 650_310_277), 13.650310277),
                 ((1_700_000_000, 123_456_789), float(Decimal('1700000000.123456789'))), ((-1, 500_000_000), -0.5)]
        for kind, make in self.stamp_types.items():
            for (sec, nanosec), expected in cases:
                with self.subTest(kind=kind, sec=sec, nanosec=nanosec):
                    result = time_utils.ros_stamp_to_sec(make(sec=sec, nanosec=nanosec))
                    self.assertIs(type(result), float)
                    self.assertEqual(result, expected)

    def test_nanosec_out_of_range_raises(self):
        """ A nanosec outside [0, 1e9) is a malformed stamp, e.g. sec and nanosec mixed up. """
        for nanosec in (-1, 1_000_000_000, 1_700_000_000):
            for convert in (time_utils.ros_stamp_to_ns, time_utils.ros_stamp_to_sec):
                with self.subTest(nanosec=nanosec, convert=convert.__name__):
                    with self.assertRaisesRegex(ValueError, f"nanosec {nanosec}"):
                        convert(SimpleNamespace(sec=1, nanosec=nanosec))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestSecToStamp(unittest.TestCase):
    """ sec_to_stamp is ros_stamp_to_sec's inverse: the stamp nearest a float time, nanosec within [0, 1e9). """

    def test_nearest_stamp(self):
        cases: list = [(12.5, (12, 500_000_000)), (0.0, (0, 0)), (1.9999999999, (2, 0)),
                       (-0.25, (-1, 750_000_000)), (1700000000.123456789, (1700000000, 123456717))]
        for t, expected in cases:
            with self.subTest(t=t):
                self.assertEqual(time_utils.sec_to_stamp(t), expected)

    def test_round_trips_through_ros_stamp_to_sec(self):
        """ Truncating instead of rounding would land 1 ns early, which a lookup with no tolerance would miss. """
        for t in (100.0 + k / 6.0 for k in range(50)):
            sec, nanosec = time_utils.sec_to_stamp(t)
            self.assertAlmostEqual(time_utils.ros_stamp_to_sec(SimpleNamespace(sec=sec, nanosec=nanosec)), t,
                                   delta=0.6e-9)


if __name__ == "__main__":
    unittest.main()
