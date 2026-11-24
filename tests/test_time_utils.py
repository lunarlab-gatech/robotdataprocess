from decimal import Decimal
import os
from robotdataprocess.utils import time_utils
import time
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


if __name__ == "__main__":
    unittest.main()
