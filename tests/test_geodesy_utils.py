from decimal import Decimal
import numpy as np
import os
import pyproj
from pyproj.exceptions import ProjError
from robotdataprocess.utils import geodesy_utils
import subprocess
import sys
import tempfile
from test_utils import skip_if_proj_grid_offline
import unittest
import unittest.mock

@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestGeodesyUtils(unittest.TestCase):

    # WGS-84 semi-major (a) and semi-minor (b) axes in meters, from the ellipsoid definition
    A: float = 6378137.0
    B: float = 6356752.314245179

    def test_geodetic_to_ecef(self):
        """ Test known WGS-84 points, including a 30 deg latitude that a sphere or sin/cos swap would get wrong. """
        cases = [("equator_prime_meridian", [0, 0, 0], [self.A, 0, 0]),
                 ("equator_90E", [0, 90, 0], [0, self.A, 0]),
                 ("equator_180", [0, 180, 0], [-self.A, 0, 0]),
                 ("equator_90W", [0, -90, 0], [0, -self.A, 0]),
                 ("north_pole", [90, 0, 0], [0, 0, self.B]),
                 ("south_pole", [-90, 0, 0], [0, 0, -self.B]),
                 ("altitude_added", [0, 0, 100], [self.A + 100, 0, 0]),
                 ("lat_30", [30, 0, 0], [5528256.639292835723, 0, 3170373.735383637767])]
        for name, lat_lon_alt, expected in cases:
            with self.subTest(case=name):
                ecef = geodesy_utils.geodetic_to_ecef(np.array([lat_lon_alt], dtype=np.float64))
                self.assertEqual(ecef.shape, (1, 3))
                np.testing.assert_allclose(ecef[0], expected, rtol=0, atol=1e-6)

    def test_geodetic_to_ecef_multiple_points_and_decimals(self):
        """ Test that each row is converted independently and Decimal object arrays are accepted. """
        lat_lon_alt = np.array([[Decimal('0'), Decimal('0'), Decimal('0')],
                                [Decimal('90'), Decimal('0'), Decimal('0')],
                                [Decimal('0'), Decimal('90'), Decimal('100')]], dtype=object)
        ecef = geodesy_utils.geodetic_to_ecef(lat_lon_alt)
        np.testing.assert_allclose(ecef, [[self.A, 0, 0], [0, 0, self.B], [0, self.A + 100, 0]], rtol=0, atol=1e-6)

    def test_ecef_to_enu(self):
        """ Test that ECEF points rotate into east/north/up at the origin, catching E/N swaps and sign errors. """
        cases = [("origin_itself", [0, 0, 0], [[self.A, 0, 0]], [[0, 0, 0]]),
                 ("north_pole_from_equator", [0, 0, 0], [[0, 0, self.B]], [[0, self.B, -self.A]]),
                 ("east_90_from_equator", [0, 0, 0], [[0, self.A, 0]], [[self.A, 0, -self.A]]),
                 ("prime_meridian_from_90E", [0, 90, 0], [[self.A, 0, 0]], [[-self.A, 0, -self.A]]),
                 ("east_90_from_lat_30", [30, 0, 0], [[0, self.A, 0]],
                  [[self.A, 18504.125313223922, -6372797.555959400733]])]
        for name, origin, ecef, expected in cases:
            with self.subTest(case=name):
                enu = geodesy_utils.ecef_to_enu(np.array(ecef, dtype=np.float64),
                                                np.array(origin, dtype=np.float64))
                self.assertEqual(enu.shape, (len(ecef), 3))
                np.testing.assert_allclose(enu, expected, rtol=0, atol=1e-6)

    def test_ecef_to_enu_multiple_points_and_decimal_origin(self):
        """ Test that each row is converted about the same origin and a Decimal object origin is accepted. """
        origin = np.array([Decimal('0'), Decimal('90'), Decimal('0')], dtype=object)
        ecef = np.array([[0, self.A, 0], [self.A, 0, 0], [0, 0, self.B]], dtype=np.float64)
        enu = geodesy_utils.ecef_to_enu(ecef, origin)
        np.testing.assert_allclose(enu, [[0, 0, 0], [-self.A, 0, -self.A], [0, self.B, -self.A]], rtol=0, atol=1e-6)

    def test_geoid_to_ellipsoid_height(self):
        """ Test that each model's geoid heights (from GeographicLib) are added, leaving latitude/longitude unchanged. """
        lat_lon_geoid = np.array([[33.7756, -84.3963, 287.5], [0, 0, 0], [0, 90, 0],
                                  [5, 78, 10], [-5, 145, -20]], dtype=np.float64)
        # PROJ's EGM96 grid has 15' spacing (vs. GeographicLib's 5'), so off-node interpolation differs by ~3 cm
        cases = [("EGM2008", 3855, [287.5 - 30.6114, 17.2260, -63.2852, 10 - 104.5565, -20 + 70.2391], 0.01),
                 ("EGM96", 5773, [287.5 - 30.8780, 17.1630, -63.2371, 10 - 104.6823, -20 + 70.4041], 0.05)]
        for name, geoid_epsg, expected_heights, tolerance in cases:
            with self.subTest(geoid=name):
                try:
                    lat_lon_ell = geodesy_utils.geoid_to_ellipsoid_height(lat_lon_geoid, geoid_epsg)
                except ProjError as e:
                    skip_if_proj_grid_offline(self, e)
                    raise

                self.assertEqual(lat_lon_ell.shape, (5, 3))
                np.testing.assert_allclose(lat_lon_ell[:, :2], lat_lon_geoid[:, :2], rtol=0, atol=1e-9)
                np.testing.assert_allclose(lat_lon_ell[:, 2], expected_heights, rtol=0, atol=tolerance)

    def test_geoid_to_ellipsoid_height_decimals(self):
        """ Test that Decimal object arrays are accepted. """
        lat_lon_geoid = np.array([[Decimal('0'), Decimal('0'), Decimal('5')]], dtype=object)
        try:
            lat_lon_ell = geodesy_utils.geoid_to_ellipsoid_height(lat_lon_geoid, 3855)
        except ProjError as e:
            skip_if_proj_grid_offline(self, e)
            raise
        np.testing.assert_allclose(lat_lon_ell, [[0, 0, 5 + 17.2260]], rtol=0, atol=0.01)

    def test_geoid_to_ellipsoid_height_restores_network_setting(self):
        """ Test that PROJ network access is restored to its previous state after both success and failure. """
        self.addCleanup(pyproj.network.set_network_enabled, pyproj.network.is_network_enabled())
        lat_lon_geoid = np.array([[0.0, 0.0, 0.0]])
        for initial in [False, True]:
            with self.subTest(initial=initial, outcome="success"):
                pyproj.network.set_network_enabled(initial)
                try:
                    geodesy_utils.geoid_to_ellipsoid_height(lat_lon_geoid, 3855)
                except ProjError as e:
                    skip_if_proj_grid_offline(self, e)
                    raise
                self.assertEqual(pyproj.network.is_network_enabled(), initial)
            with self.subTest(initial=initial, outcome="error"):
                pyproj.network.set_network_enabled(initial)
                with unittest.mock.patch.object(geodesy_utils.Transformer, 'from_crs', side_effect=ProjError("forced")):
                    with self.assertRaises(ProjError):
                        geodesy_utils.geoid_to_ellipsoid_height(lat_lon_geoid, 3855)
                self.assertEqual(pyproj.network.is_network_enabled(), initial)

    def test_geoid_to_ellipsoid_height_unavailable_grid_raises(self):
        """ Test that an uncached grid with no network raises instead of silently skipping the geoid correction. """
        script = ("import numpy as np\n"
                  "from robotdataprocess.utils import geodesy_utils\n"
                  "geodesy_utils.geoid_to_ellipsoid_height(np.array([[33.7756, -84.3963, 0.0]]), 3855)\n")
        with tempfile.TemporaryDirectory() as empty_cache_dir:
            blocked_proxy = "http://127.0.0.1:9"
            env = dict(os.environ, PROJ_USER_WRITABLE_DIRECTORY=empty_cache_dir,
                       https_proxy=blocked_proxy, HTTPS_PROXY=blocked_proxy,
                       http_proxy=blocked_proxy, HTTP_PROXY=blocked_proxy)
            result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0, "Expected an error, but the conversion succeeded")
        self.assertIn("ProjError", result.stderr)
        self.assertIn("Network error", result.stderr)

    def test_ecef_to_enu_straight_up(self):
        """ Test that a point directly above a general origin is purely +up, regardless of latitude/longitude. """
        origin = np.array([33.7756, -84.3963, 287.5])
        above = geodesy_utils.geodetic_to_ecef(np.array([[33.7756, -84.3963, 297.5]]))
        np.testing.assert_allclose(geodesy_utils.ecef_to_enu(above, origin), [[0, 0, 10]], rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
