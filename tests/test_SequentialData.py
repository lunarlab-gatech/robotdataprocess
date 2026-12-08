from decimal import Decimal
import numpy as np
import os
from robotdataprocess.data_types.Data import CoordinateFrame
from robotdataprocess.data_types.SequentialData import SequentialData
from typing import List
import unittest
import unittest.mock


def decs(values: List[str]) -> List[Decimal]:
    """ Converts a list of strings to Decimals. """
    out: List[Decimal] = []
    for v in values:
        out.append(Decimal(v))
    return out


class CountingSequentialData(SequentialData):
    """ SequentialData that counts calls to its cache-invalidation hook. """

    def __init__(self, frame_id: str, timestamps: List[Decimal]):
        super().__init__(frame_id, timestamps)
        self.invalidations: int = 0

    def _invalidate_cache(self):
        self.invalidations += 1


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestSequentialDataLock(unittest.TestCase):
    """ Locks SequentialData construction, equality, rounding and timestamp matching. """

    def test_init_zero_and_one_timestamp_no_warning(self):
        """ Zero or one timestamp skips the ordering loop entirely and prints nothing. """
        for timestamps in ([], [Decimal('3')]):
            with unittest.mock.patch('builtins.print') as mock_print:
                data = SequentialData('f', timestamps)
            mock_print.assert_not_called()
            self.assertEqual(data.len(), len(timestamps))

    def test_init_warns_only_once(self):
        """ Only the first out-of-order pair is reported. """
        with unittest.mock.patch('builtins.print') as mock_print:
            SequentialData('f', decs(['3', '2', '1']))
        mock_print.assert_called_once_with("Warning: Timestamps 3 and 2 do not come in sequential order!")

    def test_eq_shape_and_first_diff(self):
        """ __eq__ reports a shape mismatch or the first differing index; other types are NotImplemented. """
        a = SequentialData('f', decs(['1', '2', '3']))
        with unittest.mock.patch('builtins.print') as mock_print:
            self.assertFalse(a == SequentialData('f', decs(['1', '2'])))
        mock_print.assert_called_once_with("  [__eq__] timestamps shape: (3,) != (2,)")
        with unittest.mock.patch('builtins.print') as mock_print:
            self.assertFalse(a == SequentialData('f', decs(['1', '2', '4'])))
        mock_print.assert_called_once_with("  [__eq__] timestamps first diff at idx 2: 3 != 4")
        self.assertIs(a.__eq__(CoordinateFrame.FLU), NotImplemented)
        self.assertTrue(a == SequentialData('f', decs(['1', '2', '3'])))

    def test_round_timestamps_half_even(self):
        """ round_timestamps quantizes with the default ROUND_HALF_EVEN context. """
        data = SequentialData('f', decs(['0.125', '0.135', '1.5', '2.5']))
        data.round_timestamps(2)
        self.assertEqual([str(t) for t in data.timestamps], ['0.12', '0.14', '1.50', '2.50'])
        data.round_timestamps(0)
        self.assertEqual([str(t) for t in data.timestamps], ['0', '0', '2', '2'])

    def test_compute_matched_indices_both_pointer_directions(self):
        """ Two-pointer matching advances i when t1 is earlier and j when t2 is earlier; tolerance inclusive. """
        t1: np.ndarray = np.array(decs(['1.0', '2.0', '5.0']), dtype=object)
        t2: np.ndarray = np.array(decs(['0.5', '1.1', '3.0', '4.98', '7']), dtype=object)
        matched_i, matched_j = SequentialData._compute_matched_indices(t1, t2, Decimal('0.1'))
        self.assertEqual((matched_i, matched_j), ([0, 2], [1, 3]))

        # Just outside the tolerance nothing matches at index 0/1
        matched_i, matched_j = SequentialData._compute_matched_indices(t1, t2, Decimal('0.099'))
        self.assertEqual((matched_i, matched_j), ([2], [3]))

        # Empty input yields no matches
        self.assertEqual(SequentialData._compute_matched_indices(t1, np.array([], dtype=object), Decimal('1')),
                         ([], []))

    def test_crop_to_matched_masks_and_crops(self):
        """ crop_to_matched crops both objects in place and returns their keep-masks. """
        d1 = SequentialData('a', decs(['1.0', '2.0', '5.0']))
        d2 = SequentialData('b', decs(['0.5', '1.1', '3.0', '4.98', '7']))
        mask1, mask2 = SequentialData.crop_to_matched(d1, d2, Decimal('0.1'))
        np.testing.assert_array_equal(mask1, [True, False, True])
        np.testing.assert_array_equal(mask2, [False, True, False, True, False])
        self.assertEqual([str(t) for t in d1.timestamps], ['1.0', '5.0'])
        self.assertEqual([str(t) for t in d2.timestamps], ['1.1', '4.98'])

    def test_crop_to_matched_invalidates_both_caches(self):
        """ crop_to_matched calls _invalidate_cache exactly once on each object. """
        d1 = CountingSequentialData('a', decs(['1.0', '2.0']))
        d2 = CountingSequentialData('b', decs(['1.0', '3.0']))
        SequentialData.crop_to_matched(d1, d2, Decimal('0'))
        self.assertEqual((d1.invalidations, d2.invalidations), (1, 1))

    def test_compute_hertz_stats_decreasing_pair_is_not_zero(self):
        """ A negative difference is neither counted as zero nor turned into a hertz value. """
        with unittest.mock.patch('builtins.print'):
            data = SequentialData('f', decs(['0', '2', '1', '3']))
        diffs, hertz, num_zero = data.compute_hertz_stats(trim_outliers=False)
        self.assertEqual(diffs, decs(['-1', '2', '2']))
        self.assertEqual(hertz, decs(['0.5', '0.5']))
        self.assertEqual(num_zero, 0)

    def test_get_rate_and_hertz_stats_exact(self):
        """ get_rate_hz is (N-1)/duration; hertz stats are exact Decimals, sorted, with zero diffs counted. """
        with unittest.mock.patch('builtins.print'):
            data = SequentialData('f', decs(['0', '0.5', '0.5', '2']))
            self.assertEqual(data.get_rate_hz(), 1.5)
            diffs, hertz, num_zero = data.compute_hertz_stats(trim_outliers=False)
        self.assertEqual(diffs, decs(['0', '0.5', '1.5']))
        self.assertEqual(hertz, [Decimal(1) / Decimal('1.5'), Decimal('2')])
        self.assertEqual(num_zero, 1)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestCoordinateFrameLock(unittest.TestCase):
    """ Locks CoordinateFrame axis parsing and exact rotation matrices. """

    def test_axis_vector_aliases_and_invalid_letter(self):
        """ Compass letters alias to body letters; unknown letters raise. """
        self.assertEqual(CoordinateFrame._axis_vector('N'), [1, 0, 0])
        self.assertEqual(CoordinateFrame._axis_vector('S'), [-1, 0, 0])
        self.assertEqual(CoordinateFrame._axis_vector('E'), [0, -1, 0])
        self.assertEqual(CoordinateFrame._axis_vector('W'), [0, 1, 0])
        self.assertEqual(CoordinateFrame._axis_vector('D'), [0, 0, -1])
        with self.assertRaisesRegex(ValueError, "Unrecognized coordinate frame axis letter 'X'."):
            CoordinateFrame._axis_vector('X')

    def test_get_rotation_exact_matrices(self):
        """ get_rotation returns exact integer matrices; e.g. ENU -> NED swaps x/y and flips z. """
        np.testing.assert_array_equal(CoordinateFrame.get_rotation(CoordinateFrame.ENU, CoordinateFrame.NED),
                                      [[0, 1, 0], [1, 0, 0], [0, 0, -1]])
        np.testing.assert_array_equal(CoordinateFrame.get_rotation(CoordinateFrame.FLU, CoordinateFrame.RDF),
                                      [[0, -1, 0], [0, 0, -1], [1, 0, 0]])
        np.testing.assert_array_equal(CoordinateFrame.get_rotation(CoordinateFrame.FUR, CoordinateFrame.UFL),
                                      [[0, 1, 0], [1, 0, 0], [0, 0, -1]])
        self.assertTrue(np.issubdtype(CoordinateFrame.get_rotation(CoordinateFrame.FLU, CoordinateFrame.NED).dtype,
                                      np.integer))

        # NONE on either side is rejected with its own message
        for src, dst in ((CoordinateFrame.FLU, CoordinateFrame.NONE), (CoordinateFrame.NONE, CoordinateFrame.FLU)):
            with self.assertRaisesRegex(ValueError, "to/from CoordinateFrame.NONE"):
                CoordinateFrame.get_rotation(src, dst)

        # Independent check: src -> dst -> src is the identity
        round_trip: np.ndarray = (CoordinateFrame.get_rotation(CoordinateFrame.NED, CoordinateFrame.LDB)
                                  @ CoordinateFrame.get_rotation(CoordinateFrame.LDB, CoordinateFrame.NED))
        np.testing.assert_array_equal(round_trip, np.eye(3))


if __name__ == "__main__":
    unittest.main()
