from typing import Any


class NoDataNearTimeException(Exception):
    """
    Raised by a SequentialData time lookup when no sample is within the lookup tolerance of the query time, or
    when there is no sample to look at (empty data, a NaN query, or a causal query before the first sample). Its
    constructor, attributes and message match robotdatapy's exception of the same name, so callers may also raise
    it with a message string in place of ``t_desired``. Deliberately not a ``ValueError``, so it is never caught by
    handlers meant for interpolation errors.

    Attributes:
        t_desired: The queried time (or the caller's message).
        t_closest: The closest sample time (np.float64), the two bracketing sample times (a list), or None.
    """

    t_desired: Any
    t_closest: Any

    def __init__(self, t_desired: Any, t_closest: Any = None):
        self.t_desired = t_desired
        self.t_closest = t_closest
        super().__init__(f"Desired time: {t_desired}. Closest time: {t_closest}")
