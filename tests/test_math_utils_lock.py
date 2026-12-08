import numpy as np
import os
from robotdataprocess.utils.math_utils import interpolate_poses, max_pairwise_distance, nearest_index
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
import unittest

TS = np.array([0.0, 1.0, 3.0])
POS = np.array([[0.0, 0.0, 0.0], [2.0, -1.0, 4.0], [2.0, 5.0, 4.0]])
QUAT = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.7071067811865475, 0.7071067811865476], [1.0, 0.0, 0.0, 0.0]])


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestInterpolatePosesLock(unittest.TestCase):
    """ Locks interpolate_poses (lerp positions, slerp orientations) exactly, including its error cases. """

    def test_exact_values_at_endpoints_and_interior(self):
        """ Endpoints are inclusive; interior values are locked bit-exactly and match hand lerp/slerp. """
        target: np.ndarray = np.array([0.0, 0.25, 1.0, 2.5, 3.0])
        new_pos, new_quat = interpolate_poses(TS, POS, QUAT, target)
        np.testing.assert_array_equal(new_pos, [[0.0, 0.0, 0.0], [0.5, -0.25, 1.0], [2.0, -1.0, 4.0],
                                                [2.0, 3.5, 4.0], [2.0, 5.0, 4.0]])
        np.testing.assert_array_equal(new_quat, [[0.0, 0.0, 0.0, 1.0],
                                                 [0.0, 0.0, 0.19509032201612822, 0.9807852804032304],
                                                 [0.0, 0.0, 0.7071067811865475, 0.7071067811865476],
                                                 [0.9238795325112867, -5.551115123125783e-17, 0.2705980500730985,
                                                  0.27059805007309856],
                                                 [1.0, -1.1102230246251565e-16, 4.329780281177466e-17,
                                                  4.329780281177467e-17]])

        # Independent check: a quarter of the way to a 90deg yaw is a 22.5deg yaw
        self.assertAlmostEqual(R.from_quat(new_quat[1]).as_euler('xyz', degrees=True)[2], 22.5, places=12)

    def test_prebuilt_slerp_matches_quaternion_array(self):
        """ Passing a prebuilt Slerp gives identical output to passing the quaternion array. """
        target: np.ndarray = np.array([0.5, 2.0])
        pos_a, quat_a = interpolate_poses(TS, POS, QUAT, target)
        pos_b, quat_b = interpolate_poses(TS, POS, Slerp(TS, R.from_quat(QUAT)), target)
        np.testing.assert_array_equal(pos_a, pos_b)
        np.testing.assert_array_equal(quat_a, quat_b)

    def test_errors(self):
        """ Empty targets, targets just outside either end, and a wrong orientation type raise ValueError. """
        with self.assertRaisesRegex(ValueError, "target_ts must not be empty."):
            interpolate_poses(TS, POS, QUAT, np.array([]))
        for bad in (np.array([-1e-9, 1.0]), np.array([1.0, 3.0 + 1e-9])):
            with self.assertRaisesRegex(ValueError, "are outside source range"):
                interpolate_poses(TS, POS, QUAT, bad)
        with self.assertRaisesRegex(ValueError, "quat_or_slerp must be an"):
            interpolate_poses(TS, POS, QUAT.tolist(), np.array([1.0]))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestMathUtilsSmallLock(unittest.TestCase):
    """ Locks nearest_index tie/duplicate handling and return types, and max_pairwise_distance's minimum. """

    def test_nearest_index_duplicate_timestamps_pick_first(self):
        """ An exact hit on duplicated timestamps returns the first duplicate. """
        self.assertEqual(nearest_index([0.0, 1.0, 1.0, 2.0], 1.0), 1)

    def test_nearest_index_scalar_returns_python_int(self):
        """ A scalar query returns a plain int, not a numpy integer. """
        self.assertIs(type(nearest_index([0.0, 1.0], 0.2)), int)

    def test_max_pairwise_distance_single_point_raises(self):
        """ One point is rejected with the explicit message. """
        with self.assertRaisesRegex(ValueError, "Need at least 2 points to compute a pairwise distance, got 1."):
            max_pairwise_distance(np.array([[1.0, 2.0, 3.0]]))


if __name__ == "__main__":
    unittest.main()
