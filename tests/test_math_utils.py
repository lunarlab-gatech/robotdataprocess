from decimal import Decimal
import numpy as np
import os
from robotdataprocess import NoDataNearTimeException
from robotdataprocess.utils import math_utils
from rosbags.typesys import get_typestore, Stores
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
from types import SimpleNamespace
import unittest
import unittest.mock

# Robotdatapy-generated golden inputs/outputs (robotdatapy 1.0.3, numpy 1.24.4, scipy 1.13.1)
T_GOLD = np.array([[0.36, 0.48, -0.8, 1.5], [-0.8, 0.6, 0.0, -2.25], [0.48, 0.64, 0.6, 0.125], [0.0, 0.0, 0.0, 1.0]])
K_GOLD = np.array([[525.5, 0.0, 319.75], [0.0, 524.25, 241.5], [0.0, 0.0, 1.0]])
X_GOLD = np.array([[0.3, -0.2, 2.5], [-1.1, 0.4, 3.75], [0.05, 0.07, 0.9]])
PIX_GOLD = np.array([[382.81, 199.56], [165.60333333333332, 297.42], [348.94444444444446, 282.27500000000003]])

@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestNearestIndex(unittest.TestCase):

    def test_exact_matches(self):
        """ Test that a query equal to a sample returns that sample's index. """
        ts = [0.0, 1.0, 2.0, 3.0]
        for i, t in enumerate(ts):
            self.assertEqual(math_utils.nearest_index(ts, t), i)

    def test_picks_closer_neighbour(self):
        """ Test that a query between samples snaps to whichever is nearer. """
        ts = [0.0, 1.0, 2.0]
        self.assertEqual(math_utils.nearest_index(ts, 0.4), 0)
        self.assertEqual(math_utils.nearest_index(ts, 0.6), 1)
        self.assertEqual(math_utils.nearest_index(ts, 1.9), 2)

    def test_midpoint_resolves_to_earlier(self):
        """ Test that an exactly-between query takes the earlier sample. """
        self.assertEqual(math_utils.nearest_index([0.0, 1.0], 0.5), 0)

    def test_clamps_outside_range(self):
        """ Test that queries beyond either end clamp instead of raising. """
        ts = [10.0, 11.0, 12.0]
        self.assertEqual(math_utils.nearest_index(ts, -100.0), 0)
        self.assertEqual(math_utils.nearest_index(ts, 100.0), 2)

    def test_accepts_ndarray(self):
        """ Test that a numpy array works as well as a list. """
        self.assertEqual(math_utils.nearest_index(np.array([0.0, 5.0, 9.0]), 4.9), 1)

    def test_single_element(self):
        """ Test that a one-sample array always returns index 0. """
        self.assertEqual(math_utils.nearest_index([7.0], 0.0), 0)
        self.assertEqual(math_utils.nearest_index([7.0], 70.0), 0)

    def test_empty_raises(self):
        """ Test that an empty array is rejected rather than silently clamped. """
        with self.assertRaises(ValueError):
            math_utils.nearest_index([], 0.0)

    # ==================== vectorized queries ====================
    #
    # Fixtures below are regression examples pinned to the pre-vectorization scalar
    # implementation's output (confirmed identical to the vectorized to_mp4-style
    # searchsorted+clip logic it replaced by fuzzing 510k random queries), so they
    # catch a vectorized nearest_index diverging from the scalar one it must match.

    def test_vectorized_matches_scalar_on_jittered_grid(self):
        """ Test an array query against a jittered source timeline, as to_mp4 uses it. """
        ts = [0.094177, 0.438878, 0.697368, 0.76114, 0.773956, 0.786064, 0.858598, 0.975622]
        queries = [0.0, 0.083333, 0.166667, 0.25, 0.333333, 0.416667,
                   0.5, 0.583333, 0.666667, 0.75, 0.833333, 0.916667]
        expected = [0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 6, 6]
        result = math_utils.nearest_index(ts, np.array(queries))
        np.testing.assert_array_equal(result, expected)

    def test_vectorized_matches_scalar_with_ties_and_out_of_range(self):
        """ Test an array query mixing exact ties, near-ties, and both out-of-range ends. """
        ts = [0.0, 1.0, 2.0, 4.0, 4.000000001, 10.0]
        queries = [-5.0, 0.5, 1.5, 3.0, 4.0000000005, 7.0, 100.0]
        expected = [0, 0, 1, 2, 3, 4, 5]
        result = math_utils.nearest_index(ts, np.array(queries))
        np.testing.assert_array_equal(result, expected)

    def test_vectorized_result_matches_elementwise_scalar_calls(self):
        """ Test that batching queries into one array call matches calling nearest_index per-query. """
        ts = [0.094177, 0.438878, 0.697368, 0.76114, 0.773956, 0.786064, 0.858598, 0.975622]
        queries = np.linspace(0.0, 1.0, 12, endpoint=False)
        vectorized = math_utils.nearest_index(ts, queries)
        elementwise = [math_utils.nearest_index(ts, float(q)) for q in queries]
        np.testing.assert_array_equal(vectorized, elementwise)

    def test_vectorized_accepts_list_query(self):
        """ Test that a plain list of query times works as well as an ndarray. """
        ts = [0.0, 1.0, 2.0, 3.0]
        result = math_utils.nearest_index(ts, [0.4, 0.6, 1.9])
        np.testing.assert_array_equal(result, [0, 1, 2])

    def test_vectorized_empty_raises(self):
        """ Test that an empty sorted_ts is still rejected when t is an array. """
        with self.assertRaises(ValueError):
            math_utils.nearest_index([], np.array([0.0, 1.0]))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestMaxPairwiseDistance(unittest.TestCase):

    def test_3d_farthest_pair_in_middle(self):
        """ Test a 3D set whose farthest pair is neither first nor last and differs from the bounding-box diagonal. """
        # Farthest pair (3, 4, 0)-(0, 0, 12) = 13; bbox diagonal ~13.60, z range 12, first-to-last ~1.41
        points = np.array([[1, 1, 1], [3, 4, 0], [-2, 0, 0], [0, 0, 12], [1, 0, 0]], dtype=float)
        self.assertAlmostEqual(math_utils.max_pairwise_distance(points), 13.0)

    def test_planar_exact_despite_joggle(self):
        """ Test that a ground-robot (all z = 0) set, which crashes a plain hull, returns the exact unjoggled distance. """
        # Farthest pair (0, 0)-(6, 8) = 10 exactly; the 1e4 offset would make any joggle visible in the result
        points = np.array([[2, 2, 0], [0, 0, 0], [6, 0, 0], [6, 8, 0], [1, 5, 0]], dtype=float) + 1e4
        with self.assertRaises(QhullError):
            ConvexHull(points)
        self.assertEqual(math_utils.max_pairwise_distance(points), 10.0)

    def test_collinear_exact_despite_joggle(self):
        """ Test that an unordered line of points, which crashes a plain hull, returns the exact unjoggled distance. """
        # Endpoints (0, 0, 0)-(9, 12, 0) = 15 exactly; the 1e4 offset would make any joggle visible in the result
        points = np.array([[6, 8, 0], [0, 0, 0], [9, 12, 0], [3, 4, 0], [1.5, 2, 0]], dtype=float) + 1e4
        with self.assertRaises(QhullError):
            ConvexHull(points)
        self.assertEqual(math_utils.max_pairwise_distance(points), 15.0)

    def test_many_points_with_planted_diameter(self):
        """ Test 300 random points strictly inside a radius-4.9 ball plus two planted points 10 m apart. """
        rng = np.random.default_rng(0)
        directions = rng.normal(size=(300, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        points = directions * 4.9 * rng.uniform(0.0, 1.0, size=(300, 1)) ** (1 / 3)
        points = np.insert(points, 117, [5.0, 0.0, 0.0], axis=0)
        points = np.insert(points, 42, [-5.0, 0.0, 0.0], axis=0)
        self.assertAlmostEqual(math_utils.max_pairwise_distance(points), 10.0)

    def test_two_and_three_points(self):
        """ Test the small-N inputs that are too few for a 3D hull. """
        self.assertAlmostEqual(math_utils.max_pairwise_distance(np.array([[0, 0, 0], [3, 4, 0]], dtype=float)), 5.0)
        self.assertAlmostEqual(math_utils.max_pairwise_distance(
            np.array([[1, 1, 0], [0, 0, 0], [3, 4, 0]], dtype=float)), 5.0)

    def test_identical_points(self):
        """ Test that coincident points have zero extent. """
        self.assertAlmostEqual(math_utils.max_pairwise_distance(np.ones((5, 3))), 0.0)

    def test_fewer_than_two_points_raises(self):
        """ Test that 0 or 1 points, which have no meaningful extent, are rejected. """
        for n in (0, 1):
            with self.subTest(n=n), self.assertRaises(ValueError):
                math_utils.max_pairwise_distance(np.zeros((n, 3)))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestNearestIndexOptions(unittest.TestCase):
    """ The opt-in tie-break direction and tolerance of nearest_index (robotdatapy's single-index rule). """

    def test_ties_to_later_scalar_and_array(self):
        """ Exact midpoints go to the later sample with ties_to_later, the earlier one by default. """
        ts = [0.0, 0.25, 0.5, 1.0, 2.0]
        queries = np.array([0.125, 0.75, 1.5, -1.0, 3.0, 0.3, 0.5])
        np.testing.assert_array_equal(math_utils.nearest_index(ts, queries, ties_to_later=True), [1, 3, 4, 0, 4, 1, 2])
        np.testing.assert_array_equal(math_utils.nearest_index(ts, queries), [0, 2, 3, 0, 4, 1, 2])
        self.assertEqual(math_utils.nearest_index([0.0, 1.0], 0.5, ties_to_later=True), 1)
        self.assertIs(type(math_utils.nearest_index([0.0, 1.0], 0.5, ties_to_later=True)), int)

    def test_ties_to_later_duplicates(self):
        """ Duplicated samples: an exact hit takes the first duplicate, a query past the end the last one. """
        ts = [0.0, 1.0, 1.0, 2.0, 2.0]
        self.assertEqual(math_utils.nearest_index(ts, 1.0, ties_to_later=True), 1)
        self.assertEqual(math_utils.nearest_index(ts, 0.5, ties_to_later=True), 1)
        self.assertEqual(math_utils.nearest_index(ts, 1.5, ties_to_later=True), 3)
        self.assertEqual(math_utils.nearest_index(ts, 9.0, ties_to_later=True), 4)
        self.assertEqual(math_utils.nearest_index(ts, 9.0), 3)

    def test_tolerance_strict_boundary(self):
        """ A nearest sample exactly time_tol away passes; one ulp further raises with the query and nearest time. """
        ts = [0.0, 1.0, 2.0, 4.0]
        self.assertEqual(math_utils.nearest_index(ts, -0.5, tolerance=0.5), 0)
        self.assertEqual(math_utils.nearest_index(ts, 4.5, tolerance=0.5), 3)
        with self.assertRaises(NoDataNearTimeException) as ctx:
            math_utils.nearest_index(ts, -0.5000000000000001, tolerance=0.5)
        self.assertEqual(str(ctx.exception), "Desired time: -0.5000000000000001. Closest time: 0.0")
        self.assertIs(type(ctx.exception.t_desired), float)
        self.assertIs(type(ctx.exception.t_closest), np.float64)
        with self.assertRaises(NoDataNearTimeException) as ctx:
            math_utils.nearest_index(ts, 3.0, tolerance=0.5, ties_to_later=True)
        self.assertEqual((ctx.exception.t_desired, ctx.exception.t_closest), (3.0, 4.0))

    def test_tolerance_array_reports_first_offender(self):
        """ For array queries the first query whose nearest sample is out of tolerance is reported. """
        ts = np.array([0.0, 1.0, 2.0])
        np.testing.assert_array_equal(math_utils.nearest_index(ts, np.array([0.1, 1.95]), tolerance=0.1), [0, 2])
        with self.assertRaises(NoDataNearTimeException) as ctx:
            math_utils.nearest_index(ts, np.array([0.1, 0.6, 2.9]), tolerance=0.1)
        self.assertEqual((ctx.exception.t_desired, ctx.exception.t_closest), (0.6, 1.0))

    def test_no_tolerance_never_raises(self):
        """ Without a tolerance, far queries still clamp. """
        self.assertEqual(math_utils.nearest_index([0.0, 1.0], 1e9, ties_to_later=True), 1)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestInterpolatePositions(unittest.TestCase):
    """ interpolate_positions (np.interp by default) and its opt-in p0 + (p1-p0)*(t-t0)/(t1-t0) operation order. """

    TS = np.array([1700000000.72, 1700000001.3])
    POS = np.array([[3.3, -1.1, -0.2], [2.7, 0.4, -1.3]])

    def test_lerp_from_start_matches_golden_where_np_interp_differs(self):
        """ At this query robotdatapy's formula and np.interp disagree in the last bit; the option matches the golden. """
        target = np.array([1700000001.0])
        golden = np.array([[3.0103448190813813, -0.37586204770345333, -0.731034498350801]])
        lerp = math_utils.interpolate_positions(self.TS, self.POS, target, lerp_from_start=True)
        np.testing.assert_array_equal(lerp, golden)
        self.assertFalse(np.array_equal(math_utils.interpolate_positions(self.TS, self.POS, target), golden))

    def test_default_matches_interpolate_poses(self):
        """ The default is exactly the positions interpolate_poses returns. """
        ts = np.array([0.0, 1.0, 3.0])
        pos = np.array([[0.0, 0.0, 0.0], [2.0, -1.0, 4.0], [2.0, 5.0, 4.0]])
        quat = np.array([[0.0, 0.0, 0.0, 1.0]] * 3)
        target = np.array([0.0, 0.25, 1.0, 2.5, 3.0])
        expected, _ = math_utils.interpolate_poses(ts, pos, quat, target)
        np.testing.assert_array_equal(math_utils.interpolate_positions(ts, pos, target), expected)

    def test_lerp_from_start_multi_segment(self):
        """ Each query uses the segment starting at the last knot <= t; the final knot uses the last segment. """
        ts = np.array([0.0, 0.3, 1.0])
        pos = np.array([[0.1, 0.2, 0.3], [0.7, -0.1, 0.9], [1.3, 0.4, -0.6]])
        target = np.array([0.0, 0.1, 0.3, 0.65, 1.0])
        out = math_utils.interpolate_positions(ts, pos, target, lerp_from_start=True)
        segments = [0, 0, 1, 1, 1]
        for k in range(len(target)):
            i = segments[k]
            expected = pos[i] + (pos[i + 1] - pos[i]) * (target[k] - ts[i]) / (ts[i + 1] - ts[i])
            np.testing.assert_array_equal(out[k], expected)

    def test_errors(self):
        """ Empty and out-of-range targets raise as interpolate_poses does; the lerp needs two knots. """
        with self.assertRaisesRegex(ValueError, "target_ts must not be empty."):
            math_utils.interpolate_positions(self.TS, self.POS, np.array([]), lerp_from_start=True)
        with self.assertRaisesRegex(ValueError, "are outside source range"):
            math_utils.interpolate_positions(self.TS, self.POS, np.array([1700000002.0]))
        with self.assertRaisesRegex(ValueError, "needs at least 2 source timestamps"):
            math_utils.interpolate_positions(self.TS[:1], self.POS[:1], self.TS[:1], lerp_from_start=True)

    def test_interpolate_poses_forwards_option(self):
        """ interpolate_poses passes lerp_from_start through to its positions. """
        quat = np.array([[0.0, 0.0, 0.38268343236508984, 0.9238795325112867], [-0.3, 0.1, 0.5, 0.7]])
        pos, _ = math_utils.interpolate_poses(self.TS, self.POS, quat, np.array([1700000001.0]), lerp_from_start=True)
        np.testing.assert_array_equal(pos, [[3.0103448190813813, -0.37586204770345333, -0.731034498350801]])

    def test_duplicate_knots_give_nan_then_slerp_raises(self):
        """ Equal knot times: the lerp divides 0/0 (nan, RuntimeWarning) and the Slerp then raises ValueError. """
        ts = np.array([1.0, 1.0])
        pos = np.array([[1.9, -2.0, 0.3], [3.3, -1.1, -0.2]])
        with self.assertWarns(RuntimeWarning):
            out = math_utils.interpolate_positions(ts, pos, np.array([1.0]), lerp_from_start=True)
        self.assertTrue(np.all(np.isnan(out)))
        with self.assertRaisesRegex(ValueError, "Times must be in strictly increasing order."):
            with self.assertWarns(RuntimeWarning):
                math_utils.interpolate_poses(ts, pos, np.array([[0.0, 0.0, 0.0, 1.0]] * 2), np.array([1.0]),
                                             lerp_from_start=True)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestTransformHelpers(unittest.TestCase):
    """ transform / xyz-quat / xyz-rpy / pixel helpers, bitwise equal to robotdatapy's goldens. """

    def test_transform_single_vectors_ignore_axis(self):
        """ 2- or 3-element inputs of any shape take the single-vector path and keep their shape. """
        golden3 = [-1.8000000000000003, -4.45, 1.2249999999999999]
        cases = [(np.array([1.1, -2.2, 3.3]), 0, golden3), (np.array([[1.1], [-2.2], [3.3]]), 0, [[v] for v in golden3]),
                 (np.array([[1.1, -2.2, 3.3]]), 1, [golden3]), (np.array([0.7, -0.4]), 0, [1.56, -3.0500000000000003])]
        for vec, axis, expected in cases:
            out = math_utils.transform(T_GOLD, vec, axis=axis)
            self.assertEqual(out.shape, vec.shape)
            self.assertEqual(out.dtype, np.float64)
            np.testing.assert_array_equal(out, expected)

    def test_transform_point_sets(self):
        """ (N,3) with axis 0 returns a transposed (non C-contiguous) view; (3,N) with axis 1 is returned as is. """
        pts = np.array([[1.1, -2.2, 3.3], [0.5, 0.25, -7.0], [9.0, 1.0, 2.0], [-1.0, -1.5, 0.3]])
        golden = [[-1.8000000000000003, -4.45, 1.2249999999999996], [7.4, -2.5, -3.6750000000000003],
                  [3.6199999999999997, -8.850000000000001, 6.285], [0.17999999999999994, -2.3499999999999996, -1.135]]
        out0 = math_utils.transform(T_GOLD, pts)
        np.testing.assert_allclose(out0, golden, rtol=1e-12, atol=1e-12)
        self.assertFalse(out0.flags['C_CONTIGUOUS'])
        out1 = math_utils.transform(T_GOLD, pts.T, axis=1)
        np.testing.assert_allclose(out1, np.array(golden).T, rtol=1e-12, atol=1e-12)
        self.assertTrue(out1.flags['C_CONTIGUOUS'])

    def test_transform_int_points_promote_to_float(self):
        """ Integer point sets are promoted to float64 by the homogeneous padding. """
        out = math_utils.transform(T_GOLD, np.array([[1, 2, 3], [4, 5, 6]]))
        self.assertEqual(out.dtype, np.float64)
        np.testing.assert_allclose(out, [[0.4199999999999995, -1.85, 3.6849999999999996],
                                         [0.5399999999999991, -2.45, 8.844999999999999]], rtol=1e-12, atol=1e-12)

    def test_transform_to_xyz_quat(self):
        """ xyzw quaternion (scipy, non-canonical); separate returns two views of one 7-vector. """
        golden = [1.5, -2.25, 0.125, 0.19999999999999998, -0.39999999999999997, -0.39999999999999997, 0.7999999999999999]
        out = math_utils.transform_to_xyz_quat(T_GOLD)
        self.assertEqual(out.shape, (7,))
        np.testing.assert_array_equal(out, golden)
        xyz, quat = math_utils.transform_to_xyz_quat(T_GOLD, separate=True)
        np.testing.assert_array_equal(xyz, golden[:3])
        np.testing.assert_array_equal(quat, golden[3:])
        self.assertIs(xyz.base, quat.base)

    def test_xyz_quat_to_transform(self):
        """ Normalizes the xyzw quaternion; a column translation is flattened. """
        golden = [[0.7263157894736842, -0.5263157894736842, 0.4421052631578947, 1.5],
                  [0.6105263157894737, 0.7894736842105263, -0.06315789473684214, -2.25],
                  [-0.31578947368421056, 0.3157894736842105, 0.8947368421052632, 0.125], [0.0, 0.0, 0.0, 1.0]]
        np.testing.assert_array_equal(math_utils.xyz_quat_to_transform([1.5, -2.25, 0.125], [0.1, 0.2, 0.3, 0.9]), golden)
        np.testing.assert_array_equal(math_utils.xyz_quat_to_transform(np.array([[1.5], [-2.25], [0.125]]),
                                                                       np.array([0.1, 0.2, 0.3, 0.9])), golden)

    def test_transform_to_xyzrpy(self):
        """ Intrinsic ZYX euler angles reversed to roll, pitch, yaw, in radians or degrees. """
        np.testing.assert_allclose(math_utils.transform_to_xyzrpy(T_GOLD),
                                   [1.5, -2.25, 0.125, 0.8176450458327023, -0.5006547124045881, -1.1479424006619559],
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(math_utils.transform_to_xyzrpy(T_GOLD, degrees=True),
                                   [1.5, -2.25, 0.125, 46.8476102659946, -28.685402014118925, -65.77225468204583],
                                   rtol=1e-12, atol=1e-12)

    def test_non_4x4_rejected(self):
        """ The matrix decompositions require a 4x4 transform. """
        for func in (math_utils.transform_to_xyz_quat, math_utils.transform_to_xyzrpy):
            for bad in (np.eye(3), np.eye(4)[:3]):
                with self.subTest(func=func.__name__, shape=bad.shape), self.assertRaisesRegex(ValueError, "4x4"):
                    func(bad)

    def test_xyz_2_pixel(self):
        """ Full K @ X then divide by z (not fx*x/z + cx), for both stacking axes, a single point and an int K. """
        out0 = math_utils.xyz_2_pixel(X_GOLD, K_GOLD)
        np.testing.assert_array_equal(out0, PIX_GOLD)
        simplified = np.stack([K_GOLD[0, 0] * X_GOLD[:, 0] / X_GOLD[:, 2] + K_GOLD[0, 2],
                               K_GOLD[1, 1] * X_GOLD[:, 1] / X_GOLD[:, 2] + K_GOLD[1, 2]], axis=1)
        self.assertFalse(np.array_equal(simplified, out0))
        np.testing.assert_array_equal(math_utils.xyz_2_pixel(X_GOLD.T, K_GOLD, axis=1), PIX_GOLD.T)
        np.testing.assert_array_equal(math_utils.xyz_2_pixel(X_GOLD[0], K_GOLD), PIX_GOLD[:1])
        out_int = math_utils.xyz_2_pixel(X_GOLD, np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]]))
        self.assertEqual(out_int.dtype, np.float64)
        np.testing.assert_array_equal(out_int, [[380.0, 200.0], [173.33333333333334, 293.3333333333333],
                                                [347.77777777777777, 278.88888888888886]])
        with self.assertRaisesRegex(ValueError, "axis must be 0 or 1"):
            math_utils.xyz_2_pixel(X_GOLD, K_GOLD, axis=2)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestVersionStableRotations(unittest.TestCase):
    """ inverse_rotation / StableSlerp give scipy 1.15.3's numbers (the goldens) whatever scipy is installed. """

    def test_inverse_rotation_is_conjugate(self):
        """ The inverse is the conjugate [-x, -y, -z, w] (scipy 1.10 instead negates w). """
        quats = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.7071067811865475, 0.7071067811865476], [0.1, 0.2, 0.3, 0.9]]
        np.testing.assert_allclose(math_utils.inverse_rotation(R.from_quat(quats)).as_quat(),
                                   [[-0.0, -0.0, -0.0, 1.0], [-0.0, -0.0, -0.7071067811865475, 0.7071067811865476],
                                    [-0.10259783520851541, -0.20519567041703082, -0.3077935056255462,
                                     0.9233805168766387]],
                                   rtol=1e-12, atol=1e-12)

    def test_inverse_rotation_under_scipy_that_negates_w(self):
        """ Where scipy's inv() gives [x, y, z, -w] (scipy 1.10), the result is still the conjugate. """
        quats = np.array([[0.0, 0.0, 0.7071067811865475, 0.7071067811865476], [0.1, 0.2, 0.3, 0.9]])
        old_scipy_rot = SimpleNamespace(inv=lambda: R.from_quat(R.from_quat(quats).as_quat() * [1, 1, 1, -1]))
        with unittest.mock.patch.object(math_utils, '_scipy_inv_negates_w', return_value=True):
            inv = math_utils.inverse_rotation(old_scipy_rot)
        np.testing.assert_allclose(inv.as_quat(),
                                   [[-0.0, -0.0, -0.7071067811865475, 0.7071067811865476],
                                    [-0.10259783520851541, -0.20519567041703082, -0.3077935056255462,
                                     0.9233805168766387]],
                                   rtol=1e-12, atol=1e-12)

    def test_scipy_inv_negates_w_detection(self):
        """ Detects scipy 1.10 by the sign of w in the identity's inverse (cached, so the cache is cleared around). """
        self.addCleanup(math_utils._scipy_inv_negates_w.cache_clear)
        for w, negates in [(-1.0, True), (1.0, False)]:
            with self.subTest(w=w):
                fake_r = SimpleNamespace(from_quat=lambda q, w=w: SimpleNamespace(
                    inv=lambda: SimpleNamespace(as_quat=lambda: np.array([0.0, 0.0, 0.0, w]))))
                math_utils._scipy_inv_negates_w.cache_clear()
                with unittest.mock.patch.object(math_utils, 'R', fake_r):
                    self.assertIs(negates, math_utils._scipy_inv_negates_w())

    def test_stable_slerp_random_keyframes(self):
        """ Matches scipy 1.15.3, including the previous interval (alpha 1) being used at an interior keyframe time. """
        keyframes = R.from_quat([[0.1, -0.4, 0.3, 0.85], [-0.6, 0.2, 0.5, -0.1], [0.3, 0.7, -0.2, 0.4]])
        slerp = math_utils.StableSlerp([0.0, 1.0, 2.5], keyframes)
        self.assertIsInstance(slerp, Slerp)
        np.testing.assert_allclose(slerp([0.0, 0.4, 1.0, 1.75, 2.5]).as_quat(),
                                   [[0.10088665446106367, -0.40354661784425466, 0.30265996338319096, 0.8575365629190411],
                                    [0.49183142340687613, -0.4518345031963604, -0.10888288341193136, 0.736268938887665],
                                    [0.7385489458759965, -0.2461829819586655, -0.6154574548966637, 0.12309149097933277],
                                    [-0.6816959302535708, -0.34546006423594805, 0.5322866893162795, -0.36416875630746814],
                                    [-0.3396831102433786, -0.7925939239012172, 0.22645540682891907, -0.4529108136578383]],
                                   rtol=1e-12, atol=1e-12)

    def test_stable_slerp_through_180_degree_gap(self):
        """ A keyframe gap of exactly 180 deg turns the same way as scipy 1.15.3 (scipy 1.10 turns the other way). """
        keyframes = R.from_quat([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.7071067811865475, 0.7071067811865476],
                                 [1.0, 0.0, 0.0, 0.0]])
        slerp = math_utils.StableSlerp([0.0, 1.0, 3.0], keyframes)
        np.testing.assert_allclose(slerp([0.0, 0.25, 1.0, 2.5, 3.0]).as_quat(),
                                   [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.19509032201612822, 0.9807852804032304],
                                    [0.0, 0.0, 0.7071067811865475, 0.7071067811865476],
                                    [0.9238795325112867, -5.551115123125783e-17, 0.2705980500730985, 0.27059805007309856],
                                    [1.0, -1.1102230246251565e-16, 4.329780281177466e-17, 4.329780281177467e-17]],
                                   rtol=1e-12, atol=1e-12)

    def test_stable_slerp_keeps_scipy_validation(self):
        """ Too few keyframes, non-increasing times and out-of-range queries still raise scipy's ValueError. """
        with self.assertRaises(ValueError):
            math_utils.StableSlerp([0.0], R.from_quat([[0.0, 0.0, 0.0, 1.0]]))
        with self.assertRaises(ValueError):
            math_utils.StableSlerp([0.0, 0.0], R.from_quat([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]]))
        slerp = math_utils.StableSlerp([0.0, 1.0], R.from_quat([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]]))
        with self.assertRaises(ValueError):
            slerp([1.5])


if __name__ == '__main__':
    unittest.main()


class TestCorrectClock(unittest.TestCase):
    """Stamps from a clock running apart from the recording computer's, fitted to when each message was received."""

    @staticmethod
    def dec(values: list) -> np.ndarray:
        return np.array([Decimal(v) for v in values], dtype=object)

    def test_a_pure_offset_moves_every_stamp_by_it(self):
        corrected = math_utils.correct_clock(self.dec(['100.0', '100.5', '101.0']),
                                             self.dec(['271.5', '272.0', '272.5']), 0.2)
        self.assertEqual([Decimal('271.5'), Decimal('272.0'), Decimal('272.5')], list(corrected))

    def test_offset_and_drift_are_both_removed(self):
        # 171.5 s behind at first, falling 0.01 s further behind every second
        corrected = math_utils.correct_clock(self.dec(['1000.0', '1010.0', '1020.0']),
                                             self.dec(['1171.5', '1181.6', '1191.7']), 0.2)
        self.assertEqual([Decimal('1171.5'), Decimal('1181.6'), Decimal('1191.7')], list(corrected))

    def test_delivery_jitter_is_fitted_through_not_copied(self):
        # Received - stamped is 171.53, 171.47, 171.53, 171.47: the fit is 171.518 s and -0.012 s/s, by hand
        corrected = math_utils.correct_clock(self.dec(['1000', '1001', '1002', '1003']),
                                             self.dec(['1171.53', '1172.47', '1173.53', '1174.47']), 0.2)
        self.assertEqual([Decimal('1171.518'), Decimal('1172.506'), Decimal('1173.494'), Decimal('1174.482')],
                         list(corrected))

    def test_the_tolerance_is_on_the_99th_percentile_residual(self):
        # The jitter above leaves residuals of 0.012, 0.036, 0.036 and 0.012 s
        stamped = self.dec(['1000', '1001', '1002', '1003'])
        received = self.dec(['1171.53', '1172.47', '1173.53', '1174.47'])
        self.assertEqual(4, len(math_utils.correct_clock(stamped, received, 0.0361)))
        with self.assertRaisesRegex(ValueError, r"^The clock fit's 99th-percentile residual is 0\.036 s, more than "
                                                r"the 0\.0359 s allowed: the clock may have jumped\.$"):
            math_utils.correct_clock(stamped, received, 0.0359)

    def test_a_clock_that_jumped_mid_recording_is_refused(self):
        stamped = self.dec([str(1000 + i) for i in range(10)])
        received = self.dec([str(1171.5 + i) for i in range(5)] + [str(1173.5 + 5 + i) for i in range(5)])
        with self.assertRaisesRegex(ValueError, r"more than the 0\.2 s allowed: the clock may have jumped\.$"):
            math_utils.correct_clock(stamped, received, 0.2)

    def test_one_or_two_messages(self):
        self.assertEqual([Decimal('1171.75')], list(math_utils.correct_clock(self.dec(['1000.25']),
                                                                            self.dec(['1171.75']), 0.2)))
        self.assertEqual([Decimal('1171.6'), Decimal('1172.7')],
                         list(math_utils.correct_clock(self.dec(['1000.0', '1001.0']),
                                                       self.dec(['1171.6', '1172.7']), 0.2)))
        self.assertEqual([], list(math_utils.correct_clock(self.dec([]), self.dec([]), 0.2)))

    def test_nanoseconds_survive_on_real_epoch_stamps(self):
        corrected = math_utils.correct_clock(self.dec(['1797018724.000000001', '1797018725.000000001']),
                                             self.dec(['1797018895.500000001', '1797018896.500000001']), 0.2)
        self.assertEqual([Decimal('1797018895.500000001'), Decimal('1797018896.500000001')], list(corrected))

    def test_drift_on_real_epoch_stamps_keeps_nanoseconds(self):
        # 171.5 s behind and falling 1 ms/s further behind, every 4 ms (as the Go2 body's 250 Hz IMU), at 2026 epochs
        stamped = self.dec([f'1797018724.{4 * i:03d}000001' for i in range(5)])
        received = self.dec([f'1797018895.{500 + 4 * i:03d}{4 * i:03d}001' for i in range(5)])
        self.assertEqual([Decimal(f'1797018895.{500 + 4 * i:03d}{4 * i:03d}001') for i in range(5)],
                         list(math_utils.correct_clock(stamped, received, 0.2)))

    def test_stamps_and_receive_times_must_pair_up(self):
        with self.assertRaisesRegex(ValueError, r"^3 stamps but 2 receive times\.$"):
            math_utils.correct_clock(self.dec(['1', '2', '3']), self.dec(['1', '2']), 0.2)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestPoseMsgConversions(unittest.TestCase):

    def _poses(self, xyz: list, quat: list) -> dict:
        """ The same pose as a ROS2-deserialized geometry_msgs/Pose and as a plain object with its fields. """
        types = get_typestore(Stores.ROS2_HUMBLE).types
        ros2 = types['geometry_msgs/msg/Pose'](
            position=types['geometry_msgs/msg/Point'](x=xyz[0], y=xyz[1], z=xyz[2]),
            orientation=types['geometry_msgs/msg/Quaternion'](x=quat[0], y=quat[1], z=quat[2], w=quat[3]))
        plain = SimpleNamespace(position=SimpleNamespace(x=xyz[0], y=xyz[1], z=xyz[2]),
                                orientation=SimpleNamespace(x=quat[0], y=quat[1], z=quat[2], w=quat[3]))
        return {'ros2': ros2, 'plain': plain}

    def test_xyz_quat_as_floats(self):
        """ Position (3,) and xyzw quaternion (4,), each field in its own slot, as float64. """
        for kind, pose in self._poses([1.5, -2.25, 3.0], [0.1, 0.2, 0.3, 0.9]).items():
            with self.subTest(kind=kind):
                xyz, quat = math_utils.pose_msg_to_xyz_quat(pose)
                self.assertEqual((xyz.dtype, quat.dtype), (np.float64, np.float64))
                np.testing.assert_array_equal(xyz, [1.5, -2.25, 3.0])
                np.testing.assert_array_equal(quat, [0.1, 0.2, 0.3, 0.9])

    def test_xyz_quat_as_exact_decimals(self):
        """ With as_decimal, each field is Decimal(float) exactly, as OdometryData stores it, not Decimal(str). """
        for kind, pose in self._poses([1.5, -2.25, 3.0], [0.1, 0.2, 0.3, 0.9]).items():
            with self.subTest(kind=kind):
                xyz, quat = math_utils.pose_msg_to_xyz_quat(pose, as_decimal=True)
                self.assertEqual((xyz.dtype, quat.dtype), (object, object))
                self.assertEqual(list(xyz), [Decimal(1.5), Decimal(-2.25), Decimal(3.0)])
                self.assertEqual(list(quat), [Decimal(0.1), Decimal(0.2), Decimal(0.3), Decimal(0.9)])
                self.assertNotEqual(quat[0], Decimal('0.1'))

    def test_transform(self):
        """ A 90 degree yaw with a translation, and the non-unit quaternion xyz_quat_to_transform normalizes. """
        half: float = np.sqrt(0.5)
        yaw_golden = np.array([[0.0, -1.0, 0.0, 1.5], [1.0, 0.0, 0.0, -2.25], [0.0, 0.0, 1.0, 3.0], [0.0, 0.0, 0.0, 1.0]])
        for kind, pose in self._poses([1.5, -2.25, 3.0], [0.0, 0.0, half, half]).items():
            with self.subTest(kind=kind, pose='yaw'):
                T = math_utils.pose_msg_to_transform(pose)
                self.assertEqual((T.shape, T.dtype), ((4, 4), np.float64))
                np.testing.assert_allclose(T, yaw_golden, atol=1e-15)
        for kind, pose in self._poses([1.5, -2.25, 0.125], [0.1, 0.2, 0.3, 0.9]).items():
            with self.subTest(kind=kind, pose='non-unit'):
                np.testing.assert_array_equal(math_utils.pose_msg_to_transform(pose),
                                              math_utils.xyz_quat_to_transform([1.5, -2.25, 0.125], [0.1, 0.2, 0.3, 0.9]))
