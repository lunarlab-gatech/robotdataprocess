import dataclasses
from decimal import Decimal
import numpy as np
import os
from pathlib import Path
from pyproj.exceptions import ProjError
from robotdataprocess import CoordinateFrame
from robotdataprocess.data_types.GNSSData import GNSSData
from robotdataprocess.data_types.PathData import PathData
from robotdataprocess.ros.Ros2BagWrapper import Ros2BagWrapper
from rosbags.typesys import Stores
import tempfile
from typing import Dict, List
from test_utils import skip_if_proj_grid_offline
import unittest

@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestGNSSData(unittest.TestCase):

    FIXTURE_DIR = Path('.', 'tests', 'files', 'test_GNSSData', 'test_from_gpx').absolute()
    GNSSLOGGER_FIXTURE_DIR = Path('.', 'tests', 'files', 'test_GNSSData', 'test_from_gnsslogger_txt').absolute()
    PX4_MSGS_DIR = Path('.', 'tests', 'files', 'test_GNSSData', 'test_from_ros2_bag', 'msgs').absolute()
    FIX_HEADER = ('# Fix,Provider,LatitudeDegrees,LongitudeDegrees,AltitudeMeters,SpeedMps,AccuracyMeters,'
                  'BearingDegrees,UnixTimeMillis,SpeedAccuracyMps,BearingAccuracyDegrees,elapsedRealtimeNanos,'
                  'VerticalAccuracyMeters,MockLocation,NumberOfUsedSignals,VerticalSpeedAccuracyMps,SolutionType,'
                  'ExtraKeyValuePairs\n')
    GPX11_NS = 'http://www.topografix.com/GPX/1/1'
    VALID_TRKPT = '<trkpt lat="1.5" lon="2.5"><ele>3.5</ele><time>2024-03-10T00:00:01Z</time></trkpt>'

    @staticmethod
    def _gpx_doc(body: str, xmlns: str = GPX11_NS) -> str:
        """ Wraps ``body`` in a <gpx> root element, omitting the namespace if ``xmlns`` is empty. """
        ns_attr = f' xmlns="{xmlns}"' if xmlns else ''
        return f'<?xml version="1.0" encoding="UTF-8"?>\n<gpx version="1.1" creator="test"{ns_attr}>{body}</gpx>'

    @classmethod
    def _write_sensor_gps_bag(cls, bag_path: Path, topic: str, rows: List[Dict]) -> None:
        """
        Writes a ROS2 bag with one px4_msgs/SensorGps message per row, setting the fields named in the row and
        zeroing the rest. Each message is received 3.4 s after its ``time_utc_usec``, so that a reader using
        receive times instead of GPS UTC times would fail.
        """
        typestore = Ros2BagWrapper._create_typestore_with_external_msgs(Stores.ROS2_HUMBLE, cls.PX4_MSGS_DIR)
        msg_class = typestore.types['px4_msgs/msg/SensorGps']
        defaults: Dict = {'int': 0, 'float': 0.0, 'bool': False}
        with Ros2BagWrapper._create_writer2(bag_path) as writer:
            conn = writer.add_connection(topic, 'px4_msgs/msg/SensorGps', typestore=typestore)
            for row in rows:
                fields: Dict = {f.name: defaults[f.type] for f in dataclasses.fields(msg_class) if f.type in defaults}
                fields.update(row)
                receive_time_ns: int = fields['time_utc_usec'] * 1000 + 3_400_000_000
                writer.write(conn, receive_time_ns, typestore.serialize_cdr(msg_class(**fields), conn.msgtype))

    def test_from_gpx(self):
        """ Test that only track points are loaded, with exact Decimal values, UTC timestamps, fix, and sat. """
        gpx_path = self.FIXTURE_DIR / 'track.gpx'
        for path_arg in [gpx_path, str(gpx_path)]:
            with self.subTest(path_type=type(path_arg).__name__):
                gnss = GNSSData.from_gpx(path_arg, 'gnss_link', GNSSData.AltitudeReference.GEOID_EGM2008)

                self.assertEqual(gnss.frame_id, 'gnss_link')
                self.assertIs(gnss.altitude_reference, GNSSData.AltitudeReference.GEOID_EGM2008)
                self.assertEqual(gnss.timestamps.tolist(),
                                 [Decimal('1710028798'), Decimal('1710028799.25'), Decimal('1710028800.123456789'),
                                  Decimal('1710028801'), Decimal('1710028802.5')])
                self.assertEqual([str(ts) for ts in gnss.timestamps],
                                 ['1710028798', '1710028799.25', '1710028800.123456789', '1710028801', '1710028802.5'])
                self.assertEqual(gnss.lat_lon_alt.shape, (5, 3))
                self.assertEqual(gnss.lat_lon_alt.tolist(),
                                 [[Decimal('33.7760123456789012'), Decimal('-84.398765432101'), Decimal('287.5')],
                                  [Decimal('33.7761'), Decimal('-84.3988'), Decimal('-12.25')],
                                  [Decimal('33.7762'), Decimal('-84.3989'), Decimal('0')],
                                  [Decimal('33.7763'), Decimal('-84.399'), Decimal('288')],
                                  [Decimal('33.7764'), Decimal('-84.3991'), Decimal('288.75')]])
                self.assertEqual(str(gnss.lat_lon_alt[0, 0]), '33.7760123456789012')
                self.assertEqual(gnss.fix.tolist(),
                                 [GNSSData.FixType.THREE_D, GNSSData.FixType.TWO_D, GNSSData.FixType.DGPS,
                                  GNSSData.FixType.NO_FIX, GNSSData.FixType.PPS])
                self.assertEqual(gnss.sat.tolist(), [9, 4, 12, 0, 10])

    def test_from_gpx_without_fix_sat(self):
        """ Test that fix and sat are None when no track point has them. """
        gnss = GNSSData.from_gpx(self.FIXTURE_DIR / 'track_without_fix_sat.gpx', 'gnss_link',
                                 GNSSData.AltitudeReference.ELLIPSOID)

        self.assertIs(gnss.altitude_reference, GNSSData.AltitudeReference.ELLIPSOID)
        self.assertEqual(gnss.timestamps.tolist(), [Decimal('1710028801'), Decimal('1710028802.5')])
        self.assertEqual(gnss.lat_lon_alt.tolist(),
                         [[Decimal('10.5'), Decimal('-20.25'), Decimal('100.5')],
                          [Decimal('10.75'), Decimal('-20.5'), Decimal('101')]])
        self.assertIsNone(gnss.fix)
        self.assertIsNone(gnss.sat)

    def test_from_gpx_invalid_files_raise(self):
        """ Test that each unsupported or malformed GPX input raises a ValueError naming the problem. """
        point_2 = '<trkpt lat="1.6" lon="2.6"><ele>3.6</ele><time>2024-03-10T00:00:02Z</time></trkpt>'
        cases = [
            ("gpx_1_0", self._gpx_doc(f'<trk><trkseg>{self.VALID_TRKPT}</trkseg></trk>',
                                      'http://www.topografix.com/GPX/1/0'), "GPX 1.1"),
            ("no_namespace", self._gpx_doc(f'<trk><trkseg>{self.VALID_TRKPT}</trkseg></trk>', ''), "GPX 1.1"),
            ("two_trksegs", self._gpx_doc(f'<trk><trkseg>{self.VALID_TRKPT}</trkseg>'
                                          f'<trkseg>{point_2}</trkseg></trk>'),
             "Expected a single <trk> with a single <trkseg>"),
            ("two_trks", self._gpx_doc(f'<trk><trkseg>{self.VALID_TRKPT}</trkseg></trk>'
                                       f'<trk><trkseg>{point_2}</trkseg></trk>'),
             "Expected a single <trk> with a single <trkseg>"),
            ("extra_empty_trk", self._gpx_doc(f'<trk><trkseg>{self.VALID_TRKPT}</trkseg></trk><trk></trk>'),
             "Expected a single <trk> with a single <trkseg>"),
            ("no_trkpts", self._gpx_doc('<wpt lat="1.5" lon="2.5"><ele>3.5</ele>'
                                        '<time>2024-03-10T00:00:01Z</time></wpt>'), "no <trkpt>"),
            ("missing_time", self._gpx_doc('<trk><trkseg><trkpt lat="1.5" lon="2.5"><ele>3.5</ele>'
                                           '</trkpt></trkseg></trk>'), "missing <time>"),
            ("offset_time", self._gpx_doc('<trk><trkseg><trkpt lat="1.5" lon="2.5"><ele>3.5</ele>'
                                          '<time>2024-03-10T00:00:01+02:00</time></trkpt></trkseg></trk>'),
             "must be UTC"),
            ("no_timezone_time", self._gpx_doc('<trk><trkseg><trkpt lat="1.5" lon="2.5"><ele>3.5</ele>'
                                               '<time>2024-03-10T00:00:01</time></trkpt></trkseg></trk>'),
             "must be UTC"),
            ("missing_ele", self._gpx_doc('<trk><trkseg><trkpt lat="1.5" lon="2.5">'
                                          '<time>2024-03-10T00:00:01Z</time></trkpt></trkseg></trk>'),
             "missing <ele>"),
            ("invalid_fix", self._gpx_doc('<trk><trkseg><trkpt lat="1.5" lon="2.5"><ele>3.5</ele>'
                                          '<time>2024-03-10T00:00:01Z</time><fix>4d</fix></trkpt>'
                                          '</trkseg></trk>'), "Invalid GPX <fix> value '4d'"),
            ("partial_fix", self._gpx_doc('<trk><trkseg><trkpt lat="1.5" lon="2.5"><ele>3.5</ele>'
                                          '<time>2024-03-10T00:00:01Z</time><fix>3d</fix></trkpt>'
                                          f'{point_2}</trkseg></trk>'), "some <trkpt> elements have <fix>"),
            ("partial_sat", self._gpx_doc(f'<trk><trkseg>{self.VALID_TRKPT}'
                                          '<trkpt lat="1.6" lon="2.6"><ele>3.6</ele>'
                                          '<time>2024-03-10T00:00:02Z</time><sat>7</sat></trkpt>'
                                          '</trkseg></trk>'), "some <trkpt> elements have <sat>"),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            for name, text, message in cases:
                with self.subTest(case=name):
                    gpx_path = Path(tmp_dir) / f'{name}.gpx'
                    gpx_path.write_text(text)
                    with self.assertRaisesRegex(ValueError, message):
                        GNSSData.from_gpx(gpx_path, 'gnss_link', GNSSData.AltitudeReference.UNKNOWN)

    def test_from_gnsslogger_txt(self):
        """ Test that only Fix rows of the requested provider are loaded, with exact Decimal values and ms timestamps. """
        txt_path = self.GNSSLOGGER_FIXTURE_DIR / 'gnss_log.txt'
        cases = [
            ("GPS", [Decimal('1796313069'), Decimal('1796313070')],
             [[Decimal('33.7719654059'), Decimal('-84.3957377505'), Decimal('257.0')],
              [Decimal('33.7719505280'), Decimal('-84.3957393430'), Decimal('-12.25')]]),
            ("FLP", [Decimal('1796313068.336'), Decimal('1796313069.334')],
             [[Decimal('33.7719658000'), Decimal('-84.3956554000'), Decimal('273.549560546875')],
              [Decimal('33.7719589000'), Decimal('-84.3956588000'), Decimal('273.5511779785156')]])]
        for provider, timestamps, lat_lon_alt in cases:
            for path_arg in [txt_path, str(txt_path)]:
                with self.subTest(provider=provider, path_type=type(path_arg).__name__):
                    gnss = GNSSData.from_gnsslogger_txt(path_arg, 'phone_gnss', provider)

                    self.assertEqual(gnss.frame_id, 'phone_gnss')
                    self.assertIs(gnss.altitude_reference, GNSSData.AltitudeReference.ELLIPSOID)
                    self.assertEqual(gnss.timestamps.tolist(), timestamps)
                    self.assertEqual(gnss.lat_lon_alt.shape, (2, 3))
                    self.assertEqual(gnss.lat_lon_alt.tolist(), lat_lon_alt)
                    self.assertEqual([str(ts) for ts in gnss.timestamps], [str(ts) for ts in timestamps])
                    self.assertEqual([str(v) for v in gnss.lat_lon_alt[0]], [str(v) for v in lat_lon_alt[0]])
                    self.assertIsNone(gnss.fix)
                    self.assertIsNone(gnss.sat)

    def test_from_gnsslogger_txt_invalid_files_raise(self):
        """ Test that a missing or old Fix header, absent provider, or missing altitude raises a ValueError naming it. """
        gps_row = 'Fix,GPS,33.77,-84.39,257.0,0.44,14.0,212.7,1796313069000,2.06,53.0,464807093854298,22.0,0,,,,\n'
        cases = [
            ("no_fix_header", gps_row, "GPS", "no '# Fix' header"),
            ("old_fix_header", '# Fix,Provider,Latitude,Longitude,Altitude,Speed,Accuracy,(UTC)TimeInMs\n'
             'Fix,gps,33.77,-84.39,257.0,0.44,14.0,1796313069000\n', "gps",
             r"missing columns \['LatitudeDegrees', 'LongitudeDegrees', 'AltitudeMeters', 'UnixTimeMillis'\]"),
            ("provider_absent", self.FIX_HEADER + gps_row, "FLP", "No Fix rows with provider 'FLP'.*'GPS'"),
            ("no_fix_rows", self.FIX_HEADER, "GPS", "No Fix rows with provider 'GPS'"),
            ("missing_altitude", self.FIX_HEADER + gps_row.replace('257.0', ''), "GPS",
             "line 2 .*missing AltitudeMeters"),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            for name, text, provider, message in cases:
                with self.subTest(case=name):
                    txt_path = Path(tmp_dir) / f'{name}.txt'
                    txt_path.write_text(text)
                    with self.assertRaisesRegex(ValueError, message):
                        GNSSData.from_gnsslogger_txt(txt_path, 'phone_gnss', provider)

    def test_from_ros2_bag(self):
        """
        Test that SensorGps messages load with GPS UTC times, MSL altitudes, mapped fix types, and satellite counts,
        skipping a message from before the receiver knew UTC.
        """
        rows = [
            {'time_utc_usec': 0, 'latitude_deg': 1.0, 'longitude_deg': 2.0, 'altitude_msl_m': 3.0, 'fix_type': 1},
            {'time_utc_usec': 1796327787200000, 'latitude_deg': 33.7756123456789, 'longitude_deg': -84.3962987654321,
             'altitude_msl_m': 290.25, 'altitude_ellipsoid_m': 259.75, 'fix_type': 3, 'satellites_used': 14},
            {'time_utc_usec': 1796327787400001, 'latitude_deg': 33.77562, 'longitude_deg': -84.39629,
             'altitude_msl_m': -12.5, 'fix_type': 4, 'satellites_used': 15},
            {'time_utc_usec': 1796327787600000, 'latitude_deg': 33.77563, 'longitude_deg': -84.39628,
             'altitude_msl_m': 291.0, 'fix_type': 2, 'satellites_used': 4},
            {'time_utc_usec': 1796327787800000, 'latitude_deg': 33.77564, 'longitude_deg': -84.39627,
             'altitude_msl_m': 291.5, 'fix_type': 1, 'satellites_used': 3},
            {'time_utc_usec': 1796327788000000, 'latitude_deg': 33.77565, 'longitude_deg': -84.39626,
             'altitude_msl_m': 292.0, 'fix_type': 0, 'satellites_used': 0},
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            bag_path = Path(tmp_dir) / 'gps_bag'
            self._write_sensor_gps_bag(bag_path, '/drone/gps', rows)
            for path_arg in [bag_path, str(bag_path)]:
                with self.subTest(path_type=type(path_arg).__name__):
                    gnss = GNSSData.from_ros2_bag(path_arg, '/drone/gps', 'drone_gps', self.PX4_MSGS_DIR,
                                                  GNSSData.AltitudeReference.GEOID_EGM96)

                    self.assertEqual(gnss.frame_id, 'drone_gps')
                    self.assertIs(gnss.altitude_reference, GNSSData.AltitudeReference.GEOID_EGM96)
                    self.assertEqual([str(ts) for ts in gnss.timestamps],
                                     ['1796327787.2', '1796327787.400001', '1796327787.6', '1796327787.8',
                                      '1796327788'])
                    self.assertEqual(gnss.lat_lon_alt.tolist(),
                                     [[Decimal('33.7756123456789'), Decimal('-84.3962987654321'), Decimal('290.25')],
                                      [Decimal('33.77562'), Decimal('-84.39629'), Decimal('-12.5')],
                                      [Decimal('33.77563'), Decimal('-84.39628'), Decimal('291')],
                                      [Decimal('33.77564'), Decimal('-84.39627'), Decimal('291.5')],
                                      [Decimal('33.77565'), Decimal('-84.39626'), Decimal('292')]])
                    self.assertEqual([str(v) for v in gnss.lat_lon_alt[0]],
                                     ['33.7756123456789', '-84.3962987654321', '290.25'])
                    self.assertEqual(gnss.fix.tolist(),
                                     [GNSSData.FixType.THREE_D, GNSSData.FixType.DGPS, GNSSData.FixType.TWO_D,
                                      GNSSData.FixType.NO_FIX, GNSSData.FixType.NO_FIX])
                    self.assertEqual(gnss.sat.tolist(), [14, 15, 4, 3, 0])

    def test_from_ros2_bag_invalid_bags_raise(self):
        """ Test that a missing topic, an unsupported fix type, or no message with a UTC time raises a ValueError. """
        fix = {'time_utc_usec': 1796327787200000, 'latitude_deg': 33.77, 'longitude_deg': -84.39, 'fix_type': 3}
        cases = [
            ("missing_topic", '/other/gps', [fix], "Topic '/drone/gps' doesn't exist"),
            ("rtk_float", '/drone/gps', [fix, dict(fix, time_utc_usec=1796327787400000, fix_type=5)],
             "fix_type 5 .*not supported"),
            ("rtk_fixed", '/drone/gps', [dict(fix, fix_type=6)], "fix_type 6 .*not supported"),
            ("extrapolated", '/drone/gps', [dict(fix, fix_type=8)], "fix_type 8 .*not supported"),
            ("no_utc", '/drone/gps', [dict(fix, time_utc_usec=0)], "No messages on '/drone/gps' have a UTC time"),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            for name, topic, rows, message in cases:
                with self.subTest(case=name):
                    bag_path = Path(tmp_dir) / name
                    self._write_sensor_gps_bag(bag_path, topic, rows)
                    with self.assertRaisesRegex(ValueError, message):
                        GNSSData.from_ros2_bag(bag_path, '/drone/gps', 'drone_gps', self.PX4_MSGS_DIR,
                                               GNSSData.AltitudeReference.GEOID_EGM96)

    def test_to_PathData(self):
        """ Test that positions become ENU meters about the given origin, with metadata and identity orientations. """
        a: float = 6378137.0
        gnss = GNSSData('gnss_link', [Decimal('1'), Decimal('2.5'), Decimal('3')],
                        [[Decimal('0'), Decimal('0'), Decimal('0')], [Decimal('0'), Decimal('90'), Decimal('0')],
                         [Decimal('0'), Decimal('0'), Decimal('10')]],
                        GNSSData.AltitudeReference.ELLIPSOID, [GNSSData.FixType.THREE_D] * 3, [7, 8, 9])
        for origin_type, origin in [("list", [Decimal('0'), Decimal('0'), Decimal('0')]),
                                    ("ndarray", np.array([0.0, 0.0, 0.0]))]:
            with self.subTest(origin_type=origin_type):
                path = gnss.to_PathData('enu', origin)

                self.assertIs(type(path), PathData)
                self.assertEqual(path.frame_id, 'enu')
                self.assertEqual(path.frame, CoordinateFrame.ENU)
                self.assertEqual(path.timestamps.tolist(), [Decimal('1'), Decimal('2.5'), Decimal('3')])
                np.testing.assert_allclose(path.positions.astype(np.float64),
                                           [[0, 0, 0], [a, 0, -a], [0, 0, 10]], rtol=0, atol=1e-6)
                self.assertEqual(path.orientations.astype(np.float64).tolist(), [[0, 0, 0, 1]] * 3)

    def test_to_PathData_shared_origin(self):
        """ Test that two GNSSData objects converted with the same origin share one frame, and the origin is not the first point. """
        ell = GNSSData.AltitudeReference.ELLIPSOID
        origin = GNSSData('gnss_link', [Decimal('0')], [[Decimal('33.7756'), Decimal('-84.3963'), Decimal('287.5')]],
                          ell)
        shared_point = [Decimal('33.7756'), Decimal('-84.3963'), Decimal('297.5')]
        gnss_a = GNSSData('gnss_a', [Decimal('1'), Decimal('2')],
                          [shared_point, [Decimal('33.7760'), Decimal('-84.3963'), Decimal('287.5')]], ell)
        gnss_b = GNSSData('gnss_b', [Decimal('1'), Decimal('2')],
                          [[Decimal('33.7750'), Decimal('-84.3970'), Decimal('290')], shared_point], ell)

        path_a = gnss_a.to_PathData('enu', origin.lat_lon_alt[0])
        path_b = gnss_b.to_PathData('enu', origin.lat_lon_alt[0])

        # The shared point lies 10 m directly above the origin in both conversions
        np.testing.assert_allclose(path_a.positions[0].astype(np.float64), [0, 0, 10], rtol=0, atol=1e-6)
        np.testing.assert_allclose(path_b.positions[1].astype(np.float64), [0, 0, 10], rtol=0, atol=1e-6)

        # Points north/south and west of the origin land on the matching sides of it
        self.assertGreater(float(path_a.positions[1, 1]), 0)
        self.assertLess(float(path_b.positions[0, 0]), 0)
        self.assertLess(float(path_b.positions[0, 1]), 0)

    def test_to_PathData_empty_raises(self):
        """ Test that converting GNSSData with no points raises a ValueError. """
        gnss = GNSSData('gnss_link', [], np.zeros((0, 3), dtype=object), GNSSData.AltitudeReference.ELLIPSOID)
        with self.assertRaisesRegex(ValueError, "no points"):
            gnss.to_PathData('enu', [Decimal('0'), Decimal('0'), Decimal('0')])

    def test_to_PathData_geoid(self):
        """ Test that geoid-referenced points and origin get that model's geoid heights (from GeographicLib) added. """
        equator_points = [[Decimal('0'), Decimal('0'), Decimal('0')], [Decimal('0'), Decimal('90'), Decimal('0')]]
        equator_origin = [Decimal('0'), Decimal('0'), Decimal('0')]
        cases = [
            # Absolute, EGM2008: N = +17.2260 m at (0, 0) and -63.2852 m at (0, 90); uncorrected gives (a, 0, -a)
            ("absolute_EGM2008", GNSSData.AltitudeReference.GEOID_EGM2008, equator_points, equator_origin,
             [[0, 0, 0], [6378073.7148, 0, -6378154.2260]]),
            # Absolute, EGM96: N = +17.1630 m at (0, 0) and -63.2371 m at (0, 90); differs from EGM2008 by >4 cm
            ("absolute_EGM96", GNSSData.AltitudeReference.GEOID_EGM96, equator_points, equator_origin,
             [[0, 0, 0], [6378073.7629, 0, -6378154.1630]]),
            # Relative: correcting only the points (not the origin) would give -20.6 m up instead of +10 m
            ("straight_up", GNSSData.AltitudeReference.GEOID_EGM2008,
             [[Decimal('33.7756'), Decimal('-84.3963'), Decimal('297.5')]],
             [Decimal('33.7756'), Decimal('-84.3963'), Decimal('287.5')], [[0, 0, 10]])]
        for name, reference, lat_lon_alt, origin, expected in cases:
            with self.subTest(case=name):
                gnss = GNSSData('gnss_link', [Decimal(i) for i in range(len(lat_lon_alt))], lat_lon_alt, reference)
                try:
                    path = gnss.to_PathData('enu', origin)
                except ProjError as e:
                    skip_if_proj_grid_offline(self, e)
                    raise
                np.testing.assert_allclose(path.positions.astype(np.float64), expected, rtol=0, atol=0.01)

    def test_to_PathData_unknown_altitude_reference_raises(self):
        """ Test that converting GNSSData with an UNKNOWN altitude reference raises a ValueError. """
        gnss = GNSSData('gnss_link', [Decimal('1')], [[Decimal('0'), Decimal('0'), Decimal('0')]],
                        GNSSData.AltitudeReference.UNKNOWN)
        with self.assertRaisesRegex(ValueError, "UNKNOWN altitude reference"):
            gnss.to_PathData('enu', [Decimal('0'), Decimal('0'), Decimal('0')])

    def test_fix_type_from_gpx_str(self):
        """ Test that every GPX <fix> string maps to its FixType and that other strings raise. """
        expected = {'none': GNSSData.FixType.NO_FIX, '2d': GNSSData.FixType.TWO_D, '3d': GNSSData.FixType.THREE_D,
                    'dgps': GNSSData.FixType.DGPS, 'pps': GNSSData.FixType.PPS}
        for fix_str, fix_type in expected.items():
            with self.subTest(fix_str=fix_str):
                self.assertIs(GNSSData.FixType.from_gpx_str(fix_str), fix_type)
        for invalid in ['4d', 'NONE', '3D', '']:
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "Invalid GPX <fix> value"):
                    GNSSData.FixType.from_gpx_str(invalid)

    def test_init(self):
        """ Test stored attribute types and that every per-point array must match the number of timestamps. """
        timestamps = [Decimal('1'), Decimal('2')]
        lat_lon_alt = [[Decimal('1'), Decimal('2'), Decimal('3')], [Decimal('4'), Decimal('5'), Decimal('6')]]
        fix = [GNSSData.FixType.THREE_D, GNSSData.FixType.TWO_D]
        sat = [5, 6]
        egm96 = GNSSData.AltitudeReference.GEOID_EGM96

        # Matching lengths construct successfully, with and without the optional arrays
        without_optional = GNSSData('gnss_link', timestamps, lat_lon_alt, egm96)
        self.assertIsNone(without_optional.fix)
        self.assertIsNone(without_optional.sat)
        with_optional = GNSSData('gnss_link', timestamps, lat_lon_alt, egm96, fix, sat)
        self.assertIs(with_optional.altitude_reference, egm96)
        self.assertEqual(with_optional.lat_lon_alt.shape, (2, 3))
        self.assertEqual(with_optional.lat_lon_alt.tolist(), lat_lon_alt)
        self.assertIsInstance(with_optional.fix, np.ndarray)
        self.assertEqual(with_optional.fix.tolist(), fix)
        self.assertIsInstance(with_optional.sat, np.ndarray)
        self.assertEqual(with_optional.sat.dtype.kind, 'i')
        self.assertEqual(with_optional.sat.tolist(), [5, 6])

        cases = [("lat_lon_alt", (timestamps, lat_lon_alt[:1], None, None)),
                 ("fix", (timestamps, lat_lon_alt, fix[:1], None)),
                 ("sat", (timestamps, lat_lon_alt, None, sat[:1])),
                 ("timestamps", (timestamps[:1], lat_lon_alt, fix, sat))]
        for name, (ts, lla, fx, st) in cases:
            with self.subTest(short=name):
                with self.assertRaises(ValueError):
                    GNSSData('gnss_link', ts, lla, egm96, fx, st)

    def test_eq(self):
        """ Test that __eq__ detects differences in every attribute, including None vs. present fix/sat. """
        timestamps = [Decimal('1'), Decimal('2')]
        lat_lon_alt = np.array([[Decimal('1'), Decimal('2'), Decimal('3')],
                                [Decimal('4'), Decimal('5'), Decimal('6')]], dtype=object)
        fix = [GNSSData.FixType.THREE_D, GNSSData.FixType.TWO_D]
        sat = [5, 6]
        ell = GNSSData.AltitudeReference.ELLIPSOID
        base = GNSSData('gnss_link', timestamps, lat_lon_alt, ell, fix, sat)

        self.assertTrue(base == GNSSData('gnss_link', timestamps, lat_lon_alt.copy(), ell, list(fix), list(sat)))
        self.assertTrue(GNSSData('gnss_link', timestamps, lat_lon_alt, ell)
                        == GNSSData('gnss_link', timestamps, lat_lon_alt, ell))

        different_lla = lat_lon_alt.copy()
        different_lla[1, 2] = Decimal('6.5')
        cases = [("frame_id", GNSSData('other_link', timestamps, lat_lon_alt, ell, fix, sat)),
                 ("timestamps", GNSSData('gnss_link', [Decimal('1'), Decimal('3')], lat_lon_alt, ell, fix, sat)),
                 ("lat_lon_alt", GNSSData('gnss_link', timestamps, different_lla, ell, fix, sat)),
                 ("altitude_reference", GNSSData('gnss_link', timestamps, lat_lon_alt,
                                                 GNSSData.AltitudeReference.GEOID_EGM2008, fix, sat)),
                 ("fix", GNSSData('gnss_link', timestamps, lat_lon_alt, ell,
                                  [GNSSData.FixType.THREE_D, GNSSData.FixType.DGPS], sat)),
                 ("fix_none", GNSSData('gnss_link', timestamps, lat_lon_alt, ell, None, sat)),
                 ("sat", GNSSData('gnss_link', timestamps, lat_lon_alt, ell, fix, [5, 7])),
                 ("sat_none", GNSSData('gnss_link', timestamps, lat_lon_alt, ell, fix, None))]
        for name, other in cases:
            with self.subTest(differs=name):
                self.assertFalse(base == other)
                self.assertFalse(other == base)


if __name__ == "__main__":
    unittest.main()
