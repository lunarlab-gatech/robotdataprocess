import copy
import dataclasses
from decimal import Decimal
import numpy as np
import os
import pickle
from robotdataprocess import NoDataNearTimeException, SequentialDataLookupParams
from robotdataprocess.data_types.Data import CoordinateFrame
from robotdataprocess.data_types.SequentialData.SequentialData import SequentialData
from typing import List
import unittest
import unittest.mock

# Robotdatapy-generated golden lookups (robotdatapy 1.0.3): (t, interp, kwargs, method, expected)
NAN = float('nan')
LOOKUP_TIMES = [0.0, 0.25, 0.5, 1.0, 2.0]
IDX_CASES = [
    (0.5, True, {}, 'idx', ('idx', [2, 2])),
    (0.5, False, {}, 'idx', ('idx', 2)),
    (0.5, True, {'force_single': True}, 'idx', ('idx', 2)),
    (0.5, False, {'force_double': True}, 'idx', ('idx', [2, 2])),
    (0.5, True, {}, 'nearest_time', ('time', 0.5)),
    (0.5, False, {}, 'nearest_time', ('time', 0.5)),
    (0.3, True, {}, 'idx', ('idx', [1, 2])),
    (0.3, False, {}, 'idx', ('idx', 1)),
    (0.3, True, {'force_single': True}, 'idx', ('idx', 1)),
    (0.3, False, {'force_double': True}, 'idx', ('idx', [1, 2])),
    (0.3, True, {}, 'nearest_time', ('time', 0.25)),
    (0.3, False, {}, 'nearest_time', ('time', 0.25)),
    (0.6, True, {}, 'idx', ('idx', [2, 3])),
    (0.6, False, {}, 'idx', ('idx', 2)),
    (0.6, True, {'force_single': True}, 'idx', ('idx', 2)),
    (0.6, False, {'force_double': True}, 'idx', ('idx', [2, 3])),
    (0.6, True, {}, 'nearest_time', ('time', 0.5)),
    (0.6, False, {}, 'nearest_time', ('time', 0.5)),
    (1.37, True, {}, 'idx', ('raise', 'Desired time: 1.37. Closest time: [1.0, 2.0]', [1.0, 2.0])),
    (1.37, False, {}, 'idx', ('idx', 3)),
    (1.37, True, {'force_single': True}, 'idx', ('idx', 3)),
    (1.37, False, {'force_double': True}, 'idx', ('raise', 'Desired time: 1.37. Closest time: [1.0, 2.0]', [1.0, 2.0])),
    (1.37, True, {}, 'nearest_time', ('time', 1.0)),
    (1.37, False, {}, 'nearest_time', ('time', 1.0)),
    (1.45, True, {}, 'idx', ('idx', [3, 4])),
    (1.45, False, {}, 'idx', ('idx', 3)),
    (1.45, True, {'force_single': True}, 'idx', ('idx', 3)),
    (1.45, False, {'force_double': True}, 'idx', ('idx', [3, 4])),
    (1.45, True, {}, 'nearest_time', ('time', 1.0)),
    (1.45, False, {}, 'nearest_time', ('time', 1.0)),
    (0.75, True, {}, 'idx', ('idx', [2, 3])),
    (0.75, False, {}, 'idx', ('idx', 3)),
    (0.75, True, {'force_single': True}, 'idx', ('idx', 3)),
    (0.75, False, {'force_double': True}, 'idx', ('idx', [2, 3])),
    (0.75, True, {}, 'nearest_time', ('time', 1.0)),
    (0.75, False, {}, 'nearest_time', ('time', 1.0)),
    (-0.05, True, {}, 'idx', ('idx', [0, 0])),
    (-0.05, False, {}, 'idx', ('idx', 0)),
    (-0.05, True, {'force_single': True}, 'idx', ('idx', 0)),
    (-0.05, False, {'force_double': True}, 'idx', ('idx', [0, 0])),
    (-0.05, True, {}, 'nearest_time', ('time', 0.0)),
    (-0.05, False, {}, 'nearest_time', ('time', 0.0)),
    (2.08, True, {}, 'idx', ('idx', [4, 4])),
    (2.08, False, {}, 'idx', ('idx', 4)),
    (2.08, True, {'force_single': True}, 'idx', ('idx', 4)),
    (2.08, False, {'force_double': True}, 'idx', ('idx', [4, 4])),
    (2.08, True, {}, 'nearest_time', ('time', 2.0)),
    (2.08, False, {}, 'nearest_time', ('time', 2.0)),
    (-0.7, True, {}, 'idx', ('raise', 'Desired time: -0.7. Closest time: [0.0, 0.0]', [0.0, 0.0])),
    (-0.7, False, {}, 'idx', ('raise', 'Desired time: -0.7. Closest time: 0.0', 0.0)),
    (-0.7, True, {'force_single': True}, 'idx', ('raise', 'Desired time: -0.7. Closest time: 0.0', 0.0)),
    (-0.7, False, {'force_double': True}, 'idx', ('raise', 'Desired time: -0.7. Closest time: [0.0, 0.0]', [0.0, 0.0])),
    (-0.7, True, {}, 'nearest_time', ('raise', 'Desired time: -0.7. Closest time: 0.0', 0.0)),
    (-0.7, False, {}, 'nearest_time', ('raise', 'Desired time: -0.7. Closest time: 0.0', 0.0)),
    (2.7, True, {}, 'idx', ('raise', 'Desired time: 2.7. Closest time: [2.0, 2.0]', [2.0, 2.0])),
    (2.7, False, {}, 'idx', ('raise', 'Desired time: 2.7. Closest time: 2.0', 2.0)),
    (2.7, True, {'force_single': True}, 'idx', ('raise', 'Desired time: 2.7. Closest time: 2.0', 2.0)),
    (2.7, False, {'force_double': True}, 'idx', ('raise', 'Desired time: 2.7. Closest time: [2.0, 2.0]', [2.0, 2.0])),
    (2.7, True, {}, 'nearest_time', ('raise', 'Desired time: 2.7. Closest time: 2.0', 2.0)),
    (2.7, False, {}, 'nearest_time', ('raise', 'Desired time: 2.7. Closest time: 2.0', 2.0)),
    (-0.6, True, {}, 'idx', ('idx', [0, 0])),
    (-0.6, False, {}, 'idx', ('idx', 0)),
    (-0.6, True, {'force_single': True}, 'idx', ('idx', 0)),
    (-0.6, False, {'force_double': True}, 'idx', ('idx', [0, 0])),
    (-0.6, True, {}, 'nearest_time', ('time', 0.0)),
    (-0.6, False, {}, 'nearest_time', ('time', 0.0)),
    (2.6, True, {}, 'idx', ('raise', 'Desired time: 2.6. Closest time: [2.0, 2.0]', [2.0, 2.0])),
    (2.6, False, {}, 'idx', ('raise', 'Desired time: 2.6. Closest time: 2.0', 2.0)),
    (2.6, True, {'force_single': True}, 'idx', ('raise', 'Desired time: 2.6. Closest time: 2.0', 2.0)),
    (2.6, False, {'force_double': True}, 'idx', ('raise', 'Desired time: 2.6. Closest time: [2.0, 2.0]', [2.0, 2.0])),
    (2.6, True, {}, 'nearest_time', ('raise', 'Desired time: 2.6. Closest time: 2.0', 2.0)),
    (2.6, False, {}, 'nearest_time', ('raise', 'Desired time: 2.6. Closest time: 2.0', 2.0)),
    (1.5, True, {}, 'idx', ('idx', [3, 4])),
    (1.5, False, {}, 'idx', ('idx', 4)),
    (1.5, True, {'force_single': True}, 'idx', ('idx', 4)),
    (1.5, False, {'force_double': True}, 'idx', ('idx', [3, 4])),
    (1.5, True, {}, 'nearest_time', ('time', 2.0)),
    (1.5, False, {}, 'nearest_time', ('time', 2.0)),
    (NAN, True, {}, 'idx', ('raise', 'Desired time: nan. Closest time: None', None)),
    (NAN, False, {}, 'idx', ('raise', 'Desired time: nan. Closest time: None', None)),
    (NAN, True, {'force_single': True}, 'idx', ('raise', 'Desired time: nan. Closest time: None', None)),
    (NAN, False, {'force_double': True}, 'idx', ('raise', 'Desired time: nan. Closest time: None', None)),
    (NAN, True, {}, 'nearest_time', ('raise', 'Desired time: nan. Closest time: None', None)),
    (NAN, False, {}, 'nearest_time', ('raise', 'Desired time: nan. Closest time: None', None)),
]
TIE_CASES = [
    (0.125, False, {}, 'idx', ('idx', 1)),
    (0.125, False, {}, 'nearest_time', ('time', 0.25)),
    (0.75, False, {}, 'idx', ('idx', 3)),
    (0.75, False, {}, 'nearest_time', ('time', 1.0)),
    (1.5, False, {}, 'idx', ('idx', 4)),
    (1.5, False, {}, 'nearest_time', ('time', 2.0)),
]
BOUNDARY_CASES = [
    (-0.5, True, {}, 'idx', ('idx', [0, 0])),
    (-0.5, True, {'force_single': True}, 'idx', ('idx', 0)),
    (-0.5000000000000001, True, {}, 'idx', ('raise', 'Desired time: -0.5000000000000001. Closest time: [0.0, 0.0]', [0.0, 0.0])),
    (-0.5000000000000001, True, {'force_single': True}, 'idx', ('raise', 'Desired time: -0.5000000000000001. Closest time: 0.0', 0.0)),
    (4.5, True, {}, 'idx', ('idx', [3, 3])),
    (4.5, True, {'force_single': True}, 'idx', ('idx', 3)),
    (4.500000000000001, True, {}, 'idx', ('raise', 'Desired time: 4.500000000000001. Closest time: [4.0, 4.0]', [4.0, 4.0])),
    (4.500000000000001, True, {'force_single': True}, 'idx', ('raise', 'Desired time: 4.500000000000001. Closest time: 4.0', 4.0)),
    (3.0, True, {}, 'idx', ('raise', 'Desired time: 3.0. Closest time: [2.0, 4.0]', [2.0, 4.0])),
    (3.0, True, {'force_single': True}, 'idx', ('raise', 'Desired time: 3.0. Closest time: 4.0', 4.0)),
    (3.0000000000000004, True, {}, 'idx', ('raise', 'Desired time: 3.0000000000000004. Closest time: [2.0, 4.0]', [2.0, 4.0])),
    (3.0000000000000004, True, {'force_single': True}, 'idx', ('raise', 'Desired time: 3.0000000000000004. Closest time: 4.0', 4.0)),
]
CAUSAL_CASES = [
    (0.6, False, {}, 'idx', ('idx', 2)),
    (0.6, False, {}, 'nearest_time', ('time', 0.5)),
    (0.55, False, {}, 'idx', ('idx', 2)),
    (0.55, False, {}, 'nearest_time', ('time', 0.5)),
    (0.95, False, {}, 'idx', ('raise', 'Desired time: 0.95. Closest time: 0.5', 0.5)),
    (0.95, False, {}, 'nearest_time', ('raise', 'Desired time: 0.95. Closest time: 0.5', 0.5)),
    (-0.05, False, {}, 'idx', ('raise', 'Desired time: -0.05. Closest time: None', None)),
    (-0.05, False, {}, 'nearest_time', ('raise', 'Desired time: -0.05. Closest time: None', None)),
    (2.05, False, {}, 'idx', ('idx', 4)),
    (2.05, False, {}, 'nearest_time', ('time', 2.0)),
    (2.2, False, {}, 'idx', ('raise', 'Desired time: 2.2. Closest time: 2.0', 2.0)),
    (2.2, False, {}, 'nearest_time', ('raise', 'Desired time: 2.2. Closest time: 2.0', 2.0)),
    (0.5, False, {}, 'idx', ('idx', 2)),
    (0.5, False, {}, 'nearest_time', ('time', 0.5)),
]
DUPLICATE_CASES = [
    (1.0, True, {}, 'idx', ('idx', [2, 1])),
    (1.0, False, {}, 'idx', ('idx', 1)),
    (1.0, True, {}, 'nearest_time', ('time', 1.0)),
    (0.5, True, {}, 'idx', ('idx', [0, 1])),
    (0.5, False, {}, 'idx', ('idx', 1)),
    (0.5, True, {}, 'nearest_time', ('time', 1.0)),
    (1.5, True, {}, 'idx', ('idx', [2, 3])),
    (1.5, False, {}, 'idx', ('idx', 3)),
    (1.5, True, {}, 'nearest_time', ('time', 2.0)),
]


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
class TestSequentialDataLookupParams(unittest.TestCase):
    """ SequentialDataLookupParams defaults, validation and immutability. """

    def test_defaults(self):
        """ The defaults are robotdatapy's: no interpolation, 0.1 s tolerance, not causal. """
        params = SequentialDataLookupParams()
        self.assertEqual((params.interp, params.time_tol, params.causal), (False, 0.1, False))

    def test_interp_and_causal_rejected(self):
        """ Interpolating and causal lookups cannot be combined. """
        with self.assertRaisesRegex(ValueError, "Cannot interpolate and be causal."):
            SequentialDataLookupParams(interp=True, causal=True)
        SequentialDataLookupParams(interp=True)
        SequentialDataLookupParams(causal=True)

    def test_frozen(self):
        """ Fields cannot be reassigned, so validation cannot be bypassed after construction. """
        params = SequentialDataLookupParams()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            params.interp = True


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestSequentialDataLookup(unittest.TestCase):
    """ idx / nearest_time / t0 / tf, bitwise and type-exact against robotdatapy goldens. """

    def make(self, times: List[float], interp: bool = False, time_tol: float = 0.1,
             causal: bool = False) -> SequentialData:
        """ A SequentialData over float times (stored as Decimal(str(t))) with the given lookup params. """
        with unittest.mock.patch('builtins.print'):
            data = SequentialData('f', times)
        data.set_lookup_params(SequentialDataLookupParams(interp=interp, time_tol=time_tol, causal=causal))
        return data

    def check_cases(self, times: List[float], time_tol: float, cases: list, causal: bool = False):
        """ Runs (t, interp, kwargs, method, expected) golden cases and checks values, types and exceptions. """
        for t, interp, kwargs, method, expected in cases:
            with self.subTest(t=t, interp=interp, kwargs=kwargs, method=method):
                data = self.make(times, interp=interp, time_tol=time_tol, causal=causal)
                if expected[0] == 'raise':
                    with self.assertRaises(NoDataNearTimeException) as ctx:
                        getattr(data, method)(t, **kwargs)
                    self.assertEqual(str(ctx.exception), expected[1])
                    self.assertIs(ctx.exception.t_desired, t)
                    if isinstance(expected[2], list):
                        self.assertIs(type(ctx.exception.t_closest), list)
                        for got in ctx.exception.t_closest:
                            self.assertIs(type(got), np.float64)
                    elif expected[2] is not None:
                        self.assertIs(type(ctx.exception.t_closest), np.float64)
                    self.assertEqual(ctx.exception.t_closest, expected[2])
                    continue
                out = getattr(data, method)(t, **kwargs)
                if expected[0] == 'time':
                    self.assertIs(type(out), np.float64)
                    self.assertEqual(out, expected[1])
                elif isinstance(expected[1], list):
                    self.assertIs(type(out), list)
                    self.assertEqual([type(v) for v in out], [np.int64, np.int64])
                    self.assertEqual(out, expected[1])
                else:
                    self.assertIs(type(out), np.int64)
                    self.assertEqual(out, expected[1])

    def test_idx_and_nearest_time_golden_table(self):
        """ Exact samples, between samples, end clamping, beyond tolerance, gaps and NaN for every lookup mode. """
        self.check_cases(LOOKUP_TIMES, 0.6, IDX_CASES)

    def test_single_ties_go_to_later_sample(self):
        """ An exact midpoint picks the later sample (robotdatapy's strict < comparison). """
        self.check_cases(LOOKUP_TIMES, 1.0, TIE_CASES)

    def test_tolerance_is_strict(self):
        """ A sample exactly time_tol away is accepted, one ulp further is not, for brackets and single indices. """
        self.check_cases([0.0, 1.0, 2.0, 4.0], 0.5, BOUNDARY_CASES)

    def test_causal_uses_last_sample_at_or_before(self):
        """ Causal lookups take the last sample <= t even when a later one is nearer, and raise before the start. """
        self.check_cases(LOOKUP_TIMES, 0.1, CAUSAL_CASES, causal=True)

    def test_duplicate_times(self):
        """ On duplicated times an exact query brackets as [last, first]; a single lookup takes the first. """
        self.check_cases([0.0, 1.0, 1.0, 2.0], 0.5, DUPLICATE_CASES)

    def test_combine_loop_closures_duplicate_pair(self):
        """ Two equal leading times bracket as [1, 0], the pair combine_loop_closures checks for. """
        data = self.make([5.0, 5.0, 6.0], interp=True, time_tol=700.0)
        self.assertEqual(data.idx(5.0), [1, 0])

    def test_empty_raises_no_data(self):
        """ Any lookup on empty data raises with no closest time. """
        data = self.make([], interp=True)
        for method in ('idx', 'nearest_time'):
            with self.assertRaises(NoDataNearTimeException) as ctx:
                getattr(data, method)(1.0)
            self.assertEqual(str(ctx.exception), "Desired time: 1.0. Closest time: None")
            self.assertIsNone(ctx.exception.t_closest)

    def test_decimal_query_raises_type_error(self):
        """ Queries must be floats; a Decimal is rejected rather than silently converted. """
        for interp in (True, False):
            data = self.make(LOOKUP_TIMES, interp=interp, time_tol=0.6)
            with self.assertRaises(TypeError):
                data.idx(Decimal('0.3'))
            with self.assertRaises(TypeError):
                data.nearest_time(Decimal('0.3'))

    def test_int_and_numpy_queries(self):
        """ Integer and numpy float queries behave like the equal python float. """
        data = self.make([0.0, 1.0, 2.0], time_tol=0.2)
        self.assertEqual(data.idx(1), 1)
        self.assertEqual(data.idx(np.float64(1.9)), 2)
        self.assertEqual(data.nearest_time(np.int64(2)), 2.0)

    def test_force_single_and_double_together_rejected(self):
        """ Forcing both a single and a double index is rejected. """
        data = self.make(LOOKUP_TIMES)
        with self.assertRaisesRegex(ValueError, "Cannot force single and double"):
            data.idx(0.5, force_single=True, force_double=True)

    def test_causal_force_double_rejected(self):
        """ A causal lookup returns one index, so forcing a pair is rejected. """
        data = self.make(LOOKUP_TIMES, causal=True)
        with self.assertRaisesRegex(ValueError, "causal"):
            data.idx(0.5, force_double=True)

    def test_per_call_overrides_do_not_change_params(self):
        """ Keyword overrides apply to one call only; an override combining interp and causal is rejected. """
        data = self.make(LOOKUP_TIMES, time_tol=0.01)
        self.assertEqual(data.idx(0.3, interp=True, time_tol=0.6), [1, 2])
        self.assertEqual(data.nearest_time(0.95, causal=True, time_tol=0.6), 0.5)
        self.assertEqual(data.get_lookup_params(), SequentialDataLookupParams(time_tol=0.01))
        with self.assertRaises(NoDataNearTimeException):
            data.idx(0.3)
        with self.assertRaisesRegex(ValueError, "Cannot interpolate and be causal."):
            self.make(LOOKUP_TIMES, causal=True).idx(0.3, interp=True)

    def test_default_and_set_lookup_params(self):
        """ Every SequentialData starts with default params; set_lookup_params replaces them. """
        data = SequentialData('f', [0.0, 1.0])
        self.assertEqual(data.get_lookup_params(), SequentialDataLookupParams())
        new_params = SequentialDataLookupParams(interp=True, time_tol=700.0)
        data.set_lookup_params(new_params)
        self.assertIs(data.get_lookup_params(), new_params)
        self.assertEqual(data.idx(0.25), [0, 1])

    def test_copies_keep_params_and_eq_ignores_them(self):
        """ deepcopy and pickle keep the params; __eq__ compares data only. """
        data = self.make(LOOKUP_TIMES, interp=True, time_tol=0.6)
        data.idx(0.3)
        for copied in (copy.deepcopy(data), pickle.loads(pickle.dumps(data))):
            self.assertEqual(copied.get_lookup_params(), data.get_lookup_params())
            self.assertEqual(copied.idx(0.3), [1, 2])
        self.assertTrue(data == self.make(LOOKUP_TIMES))

    def test_t0_tf_are_float64(self):
        """ t0/tf are the first/last timestamps as np.float64 via float(Decimal), correctly rounded. """
        data = SequentialData('f', [Decimal('1700000000.123456789'), Decimal('1700000001.5')])
        self.assertIs(type(data.t0), np.float64)
        self.assertEqual(data.t0.hex(), float(Decimal('1700000000.123456789')).hex())
        self.assertEqual(data.t0.hex(), '0x1.954fc4007e6b7p+30')
        self.assertEqual(data.tf, 1700000001.5)

    def test_cache_follows_mutations(self):
        """ Lookups see reassigned timestamps, crops, rounding and explicitly invalidated in-place edits. """
        data = self.make([0.0, 1.0, 2.0], time_tol=0.2)
        self.assertEqual(data.tf, 2.0)
        data.timestamps = np.array([Decimal('0'), Decimal('1')], dtype=object)
        self.assertEqual((data.tf, data.idx(1.1)), (1.0, 1))
        data.round_timestamps(0)
        data.timestamps[1] = Decimal('3')
        data._invalidate_cache()
        self.assertEqual(data.tf, 3.0)
        other = self.make([3.0], time_tol=0.2)
        SequentialData.crop_to_matched(data, other, Decimal('0'))
        self.assertEqual((data.t0, data.tf), (3.0, 3.0))

    def test_cache_follows_reassignment_without_hook(self):
        """ A subclass whose hook does not call super still sees reassigned timestamps. """
        data = CountingSequentialData('a', decs(['1.0', '2.0']))
        self.assertEqual(data.t0, 1.0)
        data.timestamps = np.array(decs(['5.0']), dtype=object)
        self.assertEqual(data.t0, 5.0)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestNoDataNearTimeException(unittest.TestCase):
    """ The exception keeps robotdatapy's constructor, attributes and message. """

    def test_message_and_attributes(self):
        """ t_closest defaults to None; a message string can stand in for t_desired. """
        exc = NoDataNearTimeException("image and pose not synced")
        self.assertEqual(str(exc), "Desired time: image and pose not synced. Closest time: None")
        self.assertEqual((exc.t_desired, exc.t_closest), ("image and pose not synced", None))
        exc = NoDataNearTimeException(t_desired=1.5, t_closest=[np.float64(1.0), np.float64(2.0)])
        self.assertEqual(str(exc), "Desired time: 1.5. Closest time: [1.0, 2.0]")
        self.assertIsInstance(exc, Exception)
        self.assertNotIsInstance(exc, ValueError)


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
