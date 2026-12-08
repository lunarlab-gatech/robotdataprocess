from __future__ import annotations

from ...utils.conversion_utils import col_to_dec_arr, dec_arr_to_float_arr
from ..Data import Data, CoordinateFrame, ROSMsgLibType
import dataclasses
from decimal import Decimal
import matplotlib.pyplot as plt
from .NoDataNearTimeException import NoDataNearTimeException
import numpy as np
from .SequentialDataLookupParams import SequentialDataLookupParams
from typeguard import typechecked
from typing import Dict, List, Optional, Tuple, Union
from ...utils.math_utils import nearest_index

class SequentialData(Data):
    """
    Data class for sequential (time-ordered) data. Provides timestamps, hertz analysis,
    time lookups, and methods that should be overwritten by children.

    Attributes:
        timestamps: (N,) Decimal timestamps in seconds.
        _lookup_params: How lookups (``idx``, ``nearest_time``, ...) resolve a query time.
        _float_cache: Per attribute name, the (source array, float64 copy) pair the lookups compute on.
    """

    timestamps: np.ndarray[Decimal]
    _lookup_params: SequentialDataLookupParams
    _float_cache: Dict[str, Tuple[np.ndarray, np.ndarray]]

    @typechecked
    def __init__(self, frame_id: str, timestamps: np.ndarray | list):

        super().__init__(frame_id)
        self.timestamps = col_to_dec_arr(timestamps)
        self._lookup_params = SequentialDataLookupParams()
        self._float_cache = {}

        # Check to ensure that all timestamps are sequential
        warned = False
        for i in range(len(self.timestamps) - 1):
            if not warned and self.timestamps[i] >= self.timestamps[i+1]:
                print(f"Warning: Timestamps {self.timestamps[i]} and {self.timestamps[i+1]} do not come in sequential order!")
                warned = True

    # NOTE: Lookup params are query settings, not data, so they are not compared
    def __eq__(self, other) -> bool:
        parent_result = super().__eq__(other)
        if parent_result is not True:
            return parent_result
        if not np.array_equal(self.timestamps, other.timestamps):
            if self.timestamps.shape != other.timestamps.shape:
                print(f"  [__eq__] timestamps shape: {self.timestamps.shape} != {other.timestamps.shape}")
            else:
                idx = next(i for i in range(len(self.timestamps)) if self.timestamps[i] != other.timestamps[i])
                print(f"  [__eq__] timestamps first diff at idx {idx}: {self.timestamps[idx]} != {other.timestamps[idx]}")
            return False
        return True

    def len(self) -> int:
        """
        Returns the number of items in this data class.

        Returns:
            int: The number of timestamped entries.
        """
        return len(self.timestamps)

    def _invalidate_cache(self):
        """ Clears cached data after mutations; subclasses with their own caches extend it and call super. """
        self._float_cache = {}

    def _get_float_array(self, name: str) -> np.ndarray:
        """
        A float64 copy (``float(d)`` per element) of the array attribute ``name``, rebuilt whenever that
        attribute is reassigned or ``_invalidate_cache`` runs. Lookups compute on these, never on Decimals.

        Args:
            name: Attribute name, e.g. ``'timestamps'``.
        Returns:
            np.ndarray: The cached float64 array; do not modify it.
        """
        source: np.ndarray = getattr(self, name)
        cached = self._float_cache.get(name)
        if cached is None or cached[0] is not source:
            cached = (source, dec_arr_to_float_arr(source))
            self._float_cache[name] = cached
        return cached[1]

    # =========================================================================
    # ========================= Manipulation Methods ==========================
    # =========================================================================

    def round_timestamps(self, decimals: int):
        """
        Rounds all timestamps to the specified number of decimal places.

        Args:
            decimals: Number of decimal places to round to.
        """
        quantize_val = Decimal(10) ** -decimals
        self.timestamps = np.array([ts.quantize(quantize_val) for ts in self.timestamps])
        self._invalidate_cache()

    def crop_data(self, start: Decimal, end: Decimal):
        """
        Will crop the data so only values within [start, end] inclusive are kept.

        Args:
            start: The earliest timestamp to keep.
            end: The latest timestamp to keep.

        Raises:
            NotImplementedError: Always; must be overridden by subclasses.
        """
        raise NotImplementedError("This method needs to be overwritten by the child Data class!")

    # =========================================================================
    # ============================= Time Lookups ==============================
    # =========================================================================

    @typechecked
    def set_lookup_params(self, params: SequentialDataLookupParams) -> None:
        """ Replaces the params every lookup uses unless overridden per call. """
        self._lookup_params = params

    def get_lookup_params(self) -> SequentialDataLookupParams:
        """ The params every lookup uses unless overridden per call. """
        return self._lookup_params

    def _resolve_lookup_params(self, interp: Optional[bool], time_tol: Optional[float],
                               causal: Optional[bool]) -> SequentialDataLookupParams:
        """ This object's lookup params with the given non-None per-call overrides applied (and validated). """
        overrides: dict = {}
        if interp is not None:
            overrides['interp'] = interp
        if time_tol is not None:
            overrides['time_tol'] = time_tol
        if causal is not None:
            overrides['causal'] = causal
        return dataclasses.replace(self._lookup_params, **overrides)

    @property
    def t0(self) -> np.float64:
        """ The first timestamp, as float64. """
        return self._get_float_array('timestamps')[0]

    @property
    def tf(self) -> np.float64:
        """ The last timestamp, as float64. """
        return self._get_float_array('timestamps')[-1]

    def idx(self, t: float, force_single: bool = False, force_double: bool = False, interp: Optional[bool] = None,
            time_tol: Optional[float] = None, causal: Optional[bool] = None) -> Union[np.int64, List[np.int64]]:
        """
        Index of the sample nearest to ``t`` (a tie goes to the later sample), or, when interpolating, the indices
        ``[i0, i1]`` of the last sample <= t and the first sample >= t (both the end sample when t is outside the
        data). Timestamps are assumed sorted; computed on float64 timestamps, matching robotdatapy's ``idx``.

        Args:
            t: Query time in seconds (a float, not a Decimal).
            force_single: Return a single index even when interpolating.
            force_double: Return a bracketing pair even when not interpolating.
            interp: Per-call override of the lookup params' ``interp`` (None uses the object's params).
            time_tol: Per-call override of ``time_tol``.
            causal: Per-call override of ``causal``.
        Returns:
            np.int64 | List[np.int64]: A single index, or ``[i0, i1]``. On duplicate times equal to t, i0 > i1.
        Raises:
            ValueError: If both force flags are set, or a causal lookup is forced to return a pair.
            TypeError: If t is a Decimal.
            NoDataNearTimeException: If the data is empty, t is NaN, a causal t precedes every sample, or a
                returned sample is more than ``time_tol`` from t (each of a pair is checked).
        """
        if force_single and force_double:
            raise ValueError("Cannot force single and double")
        params = self._resolve_lookup_params(interp, time_tol, causal)
        find_double = (params.interp or force_double) and not force_single
        if params.causal and find_double:
            raise ValueError("A causal lookup returns a single index; it cannot be forced to return a pair.")

        if len(self._get_float_array('timestamps')) == 0:
            raise NoDataNearTimeException(t_desired=t)
        if isinstance(t, Decimal):
            raise TypeError(f"Lookup times must be floats, not Decimal ({t}).")
        if np.isnan(t):
            raise NoDataNearTimeException(t_desired=t)

        if params.causal or find_double:
            return SequentialData._bracketing_indices(self._get_float_array('timestamps'), t, params.time_tol,
                                                      params.causal)
        return np.int64(nearest_index(self._get_float_array('timestamps'), t, ties_to_later=True,
                                      tolerance=params.time_tol))

    def nearest_time(self, t: float, time_tol: Optional[float] = None, causal: Optional[bool] = None) -> np.float64:
        """
        The timestamp of the single sample ``idx`` picks for ``t`` (never interpolated), as float64.

        Args:
            t: Query time in seconds.
            time_tol: Per-call override of the lookup params' ``time_tol``.
            causal: Per-call override of ``causal``.
        Returns:
            np.float64: The chosen sample's timestamp.
        Raises:
            NoDataNearTimeException: As for ``idx``.
        """
        i = self.idx(t, force_single=True, time_tol=time_tol, causal=causal)
        return self._get_float_array('timestamps')[i]

    @staticmethod
    def _bracketing_indices(ts: np.ndarray, t: float, time_tol: float,
                            causal: bool) -> Union[np.int64, List[np.int64]]:
        """
        robotdatapy's two-sided bracketing: the last index with ts <= t and the first with ts >= t, each replaced
        by the other when missing (t outside the data). Causal lookups return only the former.

        Args:
            ts: (N,) sorted, non-empty float64 timestamps.
            t: Query time (not NaN).
            time_tol: Maximum allowed |ts[i] - t| for every returned index.
            causal: Return only the last index with ts <= t.
        Returns:
            np.int64 | List[np.int64]: The causal index, or ``[before, after]``.
        Raises:
            NoDataNearTimeException: If a causal t precedes every sample, or a returned sample is beyond time_tol.
        """
        before = np.searchsorted(ts, t, side='right') - 1
        after = np.searchsorted(ts, t, side='left')

        if causal:
            if before < 0:
                raise NoDataNearTimeException(t_desired=t)
            if abs(ts[before] - t) > time_tol:
                raise NoDataNearTimeException(t_desired=t, t_closest=ts[before])
            return before

        # Clamp to the end sample when t is outside the data
        if before < 0:
            before = after
        if after == len(ts):
            after = before
        if abs(ts[before] - t) > time_tol or abs(ts[after] - t) > time_tol:
            raise NoDataNearTimeException(t_desired=t, t_closest=[ts[before], ts[after]])
        return [before, after]

    # =========================================================================
    # =========================== Conversion to ROS ===========================
    # =========================================================================

    @staticmethod
    def get_ros_msg_type(libtype: ROSMsgLibType):
        """
        Will return the msgtype for the ROS message for this Data object.

        Args:
            libtype: Which ROS message library to use.

        Returns:
            The ROS message type class.

        Raises:
            NotImplementedError: Always; must be overridden by subclasses.
        """
        raise NotImplementedError("This method needs to be overwritten by the child Data class!")

    def get_ros_msg(self, libtype: ROSMsgLibType, i: int):
        """
        Will create and return a ROS message object.

        Args:
            libtype: Which ROS message library to use.
            i: Index of the data sample to convert.

        Returns:
            A ROS message populated with the data at index ``i``.

        Raises:
            NotImplementedError: Always; must be overridden by subclasses.
        """
        raise NotImplementedError("This method needs to be overwritten by the child Data class!")

    # =========================================================================
    # ============================ Data Analysis ==============================
    # =========================================================================

    def get_rate_hz(self) -> float:
        """
        Computes this sequential data's average rate, from its first to last timestamp.

        Returns:
            The average rate, in Hz.

        Raises:
            ValueError: If there are fewer than 2 data samples.
        """
        if self.len() < 2:
            raise ValueError(f"Not enough data samples to compute rate.")
        duration = float(self.timestamps[-1] - self.timestamps[0])
        return (self.len() - 1) / duration

    def compute_hertz_stats(self, trim_outliers: bool = True) -> tuple[List, List, int]:
        """
        Compute hertz statistics from timestamps.

        Args:
            trim_outliers: If True and there are more than 5 samples, remove first and last 5 values.

        Returns:
            Tuple of (hertz_diffs, hertz_values, num_zero_diffs) where:
                - hertz_diffs: List of time differences between consecutive timestamps
                - hertz_values: List of hertz values (1/diff) for non-zero differences
                - num_zero_diffs: Number of consecutive timestamp pairs with zero difference

        Raises:
            ValueError: If there are fewer than 2 data samples.
        """
        if self.len() < 2:
            raise ValueError(f"Not enough data samples to analyze hertz.")

        hertz_diffs = [self.timestamps[i] - self.timestamps[i - 1] for i in range(1, self.len())]
        hertz_values = [1 / diff for diff in hertz_diffs if diff > 0]
        num_zero_diffs = len([x for x in hertz_diffs if x == 0])

        # Sort each of these Lists
        hertz_diffs.sort()
        hertz_values.sort()

        # To remove potentially noisy values, remove first and last 5
        if trim_outliers:
            if len(hertz_diffs) <= 10:
                raise ValueError(f"Not enough data to trim outliers. Need more than 10 differences, got {len(hertz_diffs)}.")
            hertz_diffs = hertz_diffs[5:-5]
            hertz_values = hertz_values[5:-5]

        return hertz_diffs, hertz_values, num_zero_diffs

    # =========================================================================
    # ============================ Visualization ==============================
    # =========================================================================

    def hertz_analysis(self, show_plots: bool = True) -> tuple[List, List]:
        """
        Plot histograms with the sequential data hertz rates and time differences.

        Args:
            show_plots: If True, display matplotlib plots. Set to False for testing.

        Returns:
            Tuple of (hertz_diffs, hertz_values) for testing purposes.
        """
        hertz_diffs, hertz_values, num_zero_diffs = self.compute_hertz_stats()

        # Output a message if some differences are zero
        if num_zero_diffs > 0:
            print(f"Warning: Sequential Pairs of timestamps are equivalent {num_zero_diffs} times.")

        if show_plots:
            # Create histograms for the hertz values and time differences
            def create_histogram(data: List, title: str, xlabel: str, ylabel: str) -> None:
                """ Create and show a histogram from the provided data. """
                plt.figure(figsize=(10, 6))
                plt.hist(data, bins=100, color='blue', alpha=0.7)
                plt.title(title)
                plt.xlabel(xlabel)
                plt.ylabel(ylabel)
                plt.tight_layout()
                plt.grid(True)
                plt.yscale('log')
                plt.show()

            create_histogram(
                data=hertz_diffs,
                title=f'Time Differences for {self.__class__.__name__}',
                xlabel='Time Difference (seconds)',
                ylabel='Seq. Message Pairs Count (#)'
            )
            create_histogram(
                data=hertz_values,
                title=f'Hertz Analysis for {self.__class__.__name__}',
                xlabel='Hertz (Hz)',
                ylabel='Seq. Message Pairs Count (#)',
            )

        return hertz_diffs, hertz_values

    # =========================================================================
    # ===================== Multi SequentialData Methods =======================
    # =========================================================================

    @staticmethod
    def _compute_matched_indices(timestamps1: np.ndarray, timestamps2: np.ndarray,
                                 tolerance: Decimal) -> Tuple[List[int], List[int]]:
        """
        Find index pairs ``(i, j)`` such that
        ``abs(timestamps1[i] - timestamps2[j]) <= tolerance``, with each
        timestamp matched to at most one timestamp in the other array
        (one-to-one).

        Assumes both arrays are sorted. Matching uses a greedy two-pointer
        sweep: at each step, if the current pair of timestamps is within
        ``tolerance`` they are matched and both pointers advance; otherwise,
        whichever pointer is at the earlier timestamp advances alone.

        Args:
            timestamps1: The first array of (sorted) timestamps.
            timestamps2: The second array of (sorted) timestamps.
            tolerance: Maximum allowed absolute time difference between
                matched timestamps.

        Returns:
            Tuple of ``(matched_indices1, matched_indices2)``, parallel lists
            of matched indices into ``timestamps1`` and ``timestamps2``.
        """

        i, j = 0, 0
        matched_i: List[int] = []
        matched_j: List[int] = []
        while i < len(timestamps1) and j < len(timestamps2):
            diff = timestamps1[i] - timestamps2[j]
            if abs(diff) <= tolerance:
                matched_i.append(i)
                matched_j.append(j)
                i += 1
                j += 1
            elif diff < 0:
                i += 1
            else:
                j += 1

        return matched_i, matched_j

    @staticmethod
    def crop_to_matched(data1: SequentialData, data2: SequentialData,
                       tolerance: Decimal) -> Tuple[np.ndarray, np.ndarray]:
        """
        Crop two SequentialData objects in place so only mutually-matched
        entries remain: for each kept pair of indices ``(i, j)``,
        ``abs(data1.timestamps[i] - data2.timestamps[j]) <= tolerance``, and
        each timestamp is matched to at most one timestamp in the other
        object (one-to-one).

        Assumes both objects' timestamps are sorted (as ``__init__`` already
        expects). See ``_compute_matched_indices`` for the matching algorithm.

        Subclasses with additional per-timestamp arrays (e.g. images, poses,
        points) should call this method to crop ``timestamps``, then apply
        the returned masks to their own arrays.

        Args:
            data1: The first SequentialData object, cropped in place.
            data2: The second SequentialData object, cropped in place.
            tolerance: Maximum allowed absolute time difference between
                matched timestamps.

        Returns:
            Tuple of ``(mask1, mask2)``: boolean masks, relative to each
            object's original (pre-crop) timestamps, indicating which
            entries were kept.
        """

        matched_i, matched_j = SequentialData._compute_matched_indices(
            data1.timestamps, data2.timestamps, tolerance)

        mask1 = np.zeros(len(data1.timestamps), dtype=bool)
        mask1[matched_i] = True
        mask2 = np.zeros(len(data2.timestamps), dtype=bool)
        mask2[matched_j] = True

        data1.timestamps = data1.timestamps[mask1]
        data2.timestamps = data2.timestamps[mask2]
        data1._invalidate_cache()
        data2._invalidate_cache()

        return mask1, mask2
