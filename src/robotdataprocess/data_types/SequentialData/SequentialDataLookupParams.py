from dataclasses import dataclass


@dataclass(frozen=True)
class SequentialDataLookupParams:
    """
    How a SequentialData resolves a query time to its samples in ``idx``, ``nearest_time`` and the lookups built
    on them (``PathData.pose``, ``ImageData.img``, ...). Frozen, so use ``SequentialData.set_lookup_params`` with a
    new instance to change them.

    Attributes:
        interp: Bracket the query with the samples on either side (for interpolation) instead of picking one.
        time_tol: Maximum seconds between the query and each sample used; a larger gap (strict ``>``) raises
            ``NoDataNearTimeException``.
        causal: Only use the last sample at or before the query. Cannot be combined with ``interp``.
    """

    interp: bool = False
    time_tol: float = 0.1
    causal: bool = False

    def __post_init__(self) -> None:
        if self.interp and self.causal:
            raise ValueError("Cannot interpolate and be causal.")
