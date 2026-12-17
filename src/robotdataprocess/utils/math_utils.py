from __future__ import annotations

from ..data_types.SequentialData.NoDataNearTimeException import NoDataNearTimeException
from decimal import Decimal
import functools
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
from typing import Any, Optional, Sequence, Tuple, Union


def max_pairwise_distance(points: np.ndarray) -> float:
    """
    Returns the largest distance between any two of ``points`` (N, 3), comparing only convex hull
    vertices since the farthest pair always lies on the hull. ``QJ`` joggles Qhull's internal copy
    so near-planar or collinear sets (e.g. ground robots) still yield a hull; distances are still
    measured between the original, unjoggled points.

    Args:
        points: (N, 3) array of positions.
    Returns:
        float: The largest pairwise distance.
    Raises:
        ValueError: If there are fewer than 2 points.
    """
    if len(points) < 2:
        raise ValueError(f"Need at least 2 points to compute a pairwise distance, got {len(points)}.")

    # Too few points to build a hull, but few enough to compare every pair directly
    if len(points) <= points.shape[1]:
        return float(pdist(points).max())
    hull = ConvexHull(points, qhull_options="QJ")
    return float(pdist(points[hull.vertices]).max())


def nearest_index(sorted_ts: Union[np.ndarray, Sequence[float]],
                   t: Union[float, np.ndarray, Sequence[float]],
                   ties_to_later: bool = False, tolerance: Optional[float] = None) -> Union[int, np.ndarray]:
    """
    Index (or indices) of the entry/entries in a sorted timestamp array closest to
    query time(s).

    Snaps a time onto an existing sample grid -- e.g. anchoring a loop closure's
    timestamp onto the pose-graph vertices it must reference. A query outside the
    array's range clamps to the nearest end rather than raising, and a query exactly
    between two samples resolves to the earlier one (the later one with ``ties_to_later``).

    Args:
        sorted_ts: (N,) timestamps, sorted ascending.
        t: A single query timestamp, or an (M,) array of query timestamps.
        ties_to_later: Resolve exact ties to the later sample, as robotdatapy's single-index lookup does.
        tolerance: If given, raise when a query's nearest timestamp is more than this many seconds away
            (a difference exactly equal to it passes).

    Returns:
        A python int for a scalar t, or an (M,) int array for an array t -- the
        index/indices into sorted_ts of the closest timestamp(s).

    Raises:
        ValueError: If sorted_ts is empty.
        NoDataNearTimeException: If ``tolerance`` is given and a query's nearest timestamp is beyond it; the
            first such query and its nearest timestamp are reported.
    """
    ts = np.asarray(sorted_ts, dtype=np.float64)
    if ts.size == 0:
        raise ValueError("sorted_ts must not be empty.")

    is_scalar = np.ndim(t) == 0
    queries = np.atleast_1d(np.asarray(t, dtype=np.float64))

    right_idx = np.clip(np.searchsorted(ts, queries, side='left'), 0, ts.size - 1)
    left_idx = np.clip(right_idx - 1, 0, ts.size - 1)
    right_dist = np.abs(ts[right_idx] - queries)
    left_dist = np.abs(ts[left_idx] - queries)
    if ties_to_later:
        use_right = right_dist <= left_dist
    else:
        use_right = right_dist < left_dist
    indices = np.where(use_right, right_idx, left_idx)

    # Report the first query whose nearest timestamp is out of tolerance
    if tolerance is not None:
        for k in range(len(queries)):
            if abs(ts[indices[k]] - queries[k]) > tolerance:
                t_desired = t if is_scalar else queries[k]
                raise NoDataNearTimeException(t_desired=t_desired, t_closest=ts[indices[k]])

    return int(indices[0]) if is_scalar else indices


def interpolate_positions(ts: np.ndarray, pos: np.ndarray, target_ts: np.ndarray,
                          lerp_from_start: bool = False) -> np.ndarray:
    """
    Linearly interpolate positions at target timestamps.

    By default each axis uses ``np.interp``. With ``lerp_from_start`` each target instead uses robotdatapy's
    operation order ``p0 + (p1 - p0) * (t - t0) / (t1 - t0)`` on the segment starting at the last source
    timestamp <= t (the last segment for t == ts[-1]); the two orders round differently in the last bit.

    Args:
        ts: (N,) float64 array of source timestamps (must be sorted ascending).
        pos: (N, 3) float64 array of positions.
        target_ts: (M,) float64 array of target timestamps. Must be within [ts[0], ts[-1]].
        lerp_from_start: Use robotdatapy's operation order instead of ``np.interp``.

    Returns:
        (M, 3) float64 interpolated positions.

    Raises:
        ValueError: If target_ts is empty, any target timestamp is outside the source range, or
            ``lerp_from_start`` is given fewer than 2 source timestamps.
    """
    if len(target_ts) == 0:
        raise ValueError("target_ts must not be empty.")

    if np.any(target_ts < ts[0]) or np.any(target_ts > ts[-1]):
        raise ValueError(
            f"Target timestamps [{target_ts.min()}, {target_ts.max()}] are outside "
            f"source range [{ts[0]}, {ts[-1]}]."
        )

    if not lerp_from_start:
        new_pos = np.zeros((len(target_ts), 3), dtype=np.float64)
        for i in range(3):
            new_pos[:, i] = np.interp(target_ts, ts, pos[:, i])
        return new_pos

    if len(ts) < 2:
        raise ValueError("lerp_from_start needs at least 2 source timestamps.")

    # Pick each target's segment, then evaluate p0 + ((p1 - p0) * (t - t0)) / (t1 - t0) in that order
    seg = np.clip(np.searchsorted(ts, target_ts, side='right') - 1, 0, len(ts) - 2)
    p0 = pos[seg]
    p1 = pos[seg + 1]
    elapsed = (target_ts - ts[seg])[:, np.newaxis]
    duration = (ts[seg + 1] - ts[seg])[:, np.newaxis]
    return p0 + (p1 - p0) * elapsed / duration


@functools.lru_cache(maxsize=None)
def _scipy_inv_negates_w() -> bool:
    """ Whether the installed scipy's Rotation.inv() negates w (scipy 1.10) instead of conjugating (scipy 1.15). """
    return bool(R.from_quat([0.0, 0.0, 0.0, 1.0]).inv().as_quat()[3] < 0)


def inverse_rotation(rot: R) -> R:
    """
    Returns the inverse of ``rot`` as the conjugate quaternion [-x, -y, -z, w], as scipy 1.15's
    Rotation.inv() does, so results don't depend on the installed scipy: scipy 1.10 (used with
    Python 3.8) returns [x, y, z, -w] instead, the same rotation with the opposite sign.

    Args:
        rot (R): A single or stacked scipy Rotation.
    Returns:
        R: The inverse rotation(s).
    """
    inv: R = rot.inv()
    if _scipy_inv_negates_w():
        return R.from_quat(-inv.as_quat())
    return inv


class StableSlerp(Slerp):
    """
    A scipy Slerp whose per-interval rotations use ``inverse_rotation``, so interpolating across a
    keyframe gap of exactly 180 deg turns the same way on every scipy version (scipy 1.10's inv()
    sign convention turns it the other way). Validation and evaluation are scipy's own.

    Attributes:
        rotvecs: Rotation vector from each keyframe to the next.
    """

    rotvecs: np.ndarray

    def __init__(self, times: Union[np.ndarray, Sequence[float]], rotations: R):
        super().__init__(times, rotations)
        self.rotvecs = (inverse_rotation(rotations[:-1]) * rotations[1:]).as_rotvec()


def interpolate_poses(ts: np.ndarray, pos: np.ndarray,
                      quat_or_slerp: Union[np.ndarray, Slerp],
                      target_ts: np.ndarray, lerp_from_start: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """
    Interpolate poses at target timestamps using linear interpolation for
    positions and SLERP for orientations.

    Args:
        ts: (N,) float64 array of source timestamps (must be sorted ascending).
        pos: (N, 3) float64 array of positions.
        quat_or_slerp: Either an (N, 4) float64 array of quaternions in xyzw
            format, or a pre-built ``StableSlerp`` object.
            Passing a pre-built ``StableSlerp`` avoids rebuilding it on every call,
            which significantly speeds up repeated queries against the same
            trajectory.
        target_ts: (M,) float64 array of target timestamps. Must be within
            [ts[0], ts[-1]].
        lerp_from_start: Interpolate positions in robotdatapy's operation order;
            see ``interpolate_positions``.

    Returns:
        new_pos: (M, 3) float64 interpolated positions.
        new_quat: (M, 4) float64 interpolated quaternions in xyzw format.

    Raises:
        ValueError: If target_ts is empty, any target timestamp is outside
            the source range, or quat_or_slerp is not a valid type.
    """

    # Linear interpolation for position
    new_pos = interpolate_positions(ts, pos, target_ts, lerp_from_start)

    if isinstance(quat_or_slerp, np.ndarray):
        slerp = StableSlerp(ts, R.from_quat(quat_or_slerp))
    elif isinstance(quat_or_slerp, Slerp):
        slerp = quat_or_slerp
    else:
        raise ValueError("quat_or_slerp must be an (N, 4) quaternion array or a Slerp object.")

    # SLERP for orientation
    new_quat = slerp(target_ts).as_quat()  # returns xyzw by default

    return new_pos, new_quat


def _transform_vec(T: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """ Applies T to one vector of any shape, zero-padding it to T's dimension before the homogeneous 1. """
    flat_vec = vec.reshape(-1)
    padded_vec = np.concatenate([flat_vec, np.zeros((T.shape[0] - 1 - flat_vec.shape[0]))]).reshape(-1)
    homogeneous_vec = np.concatenate([padded_vec, np.ones((T.shape[0] - padded_vec.shape[0]))]).reshape((-1, 1))
    transformed = T @ homogeneous_vec
    return transformed.reshape(-1)[:flat_vec.shape[0]].reshape(vec.shape)


def transform(T: np.ndarray, vecs: np.ndarray, axis: int = 0) -> np.ndarray:
    """
    Applies a homogeneous transform to points with a single ``T @ [X; 1]`` matmul (robotdatapy's operation
    order). An input of 2 or 3 elements is treated as one vector whatever its shape or ``axis``.

    Args:
        T: (D+1, D+1) homogeneous transform.
        vecs: (N, D) points for axis 0, (D, N) for axis 1, or a single 2/3-element vector of any shape.
        axis: The axis along which the points are stacked.
    Returns:
        np.ndarray: The transformed points in the input's layout; for axis 0 a transposed (non C-contiguous) view.
    """
    if vecs.size == 2 or vecs.size == 3:
        return _transform_vec(T, vecs)

    # Stack points as columns, pad with zero rows up to T's dimension, then a row of ones
    columns = vecs if axis == 1 else vecs.T
    zero_padded = np.vstack([columns, np.zeros((T.shape[0] - 1 - columns.shape[0], columns.shape[1]))])
    one_padded = np.vstack([zero_padded, np.ones((1, columns.shape[1]))])
    transformed = (T @ one_padded)[:columns.shape[0], :]
    return transformed if axis == 1 else transformed.T


def _check_4x4(T: np.ndarray) -> None:
    """ Raises ValueError unless T is a 4x4 matrix. """
    if T.shape != (4, 4):
        raise ValueError(f"T must be a 4x4 transform, got shape {T.shape}.")


def transform_to_xyz_quat(T: np.ndarray, separate: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Splits a 4x4 transform into its translation and scipy xyzw quaternion.

    Args:
        T: 4x4 rigid body transform.
        separate: Return translation and quaternion as two arrays (views of one 7-vector).
    Returns:
        np.ndarray | Tuple[np.ndarray, np.ndarray]: (7,) x, y, z, qx, qy, qz, qw, or ((3,), (4,)) if separate.
    Raises:
        ValueError: If T is not 4x4.
    """
    _check_4x4(T)
    xyz_quat = np.zeros(7)
    xyz_quat[:3] = T[:3, 3]
    xyz_quat[3:] = R.from_matrix(T[:3, :3]).as_quat()
    if separate:
        return xyz_quat[:3], xyz_quat[3:]
    return xyz_quat


def xyz_quat_to_transform(xyz: Union[np.ndarray, Sequence[float]], quat: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
    """
    Builds a 4x4 transform from a translation and an xyzw quaternion (normalized by scipy).

    Args:
        xyz: Translation with 3 elements, in any shape.
        quat: Quaternion in x, y, z, w order.
    Returns:
        np.ndarray: The 4x4 float64 transform.
    """
    T = np.eye(4)
    T[:3, :3] = R.from_quat(np.array(quat)).as_matrix()
    T[:3, 3] = np.array(xyz).reshape(-1)
    return T


def pose_msg_to_xyz_quat(pose: Any, as_decimal: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reads a ROS ``geometry_msgs/Pose`` (rclpy, rospy or rosbags) into its position and xyzw quaternion.

    Args:
        pose: An object with ``position.x/y/z`` and ``orientation.x/y/z/w`` fields.
        as_decimal: Whether to return each field as its exact ``Decimal`` instead of a float.
    Returns:
        Tuple[np.ndarray, np.ndarray]: The (3,) position and (4,) quaternion, float64 or object arrays of ``Decimal``.
    """
    fields: list = [pose.position.x, pose.position.y, pose.position.z,
                    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
    values: np.ndarray = np.array([Decimal(f) for f in fields], dtype=object) if as_decimal \
        else np.array(fields, dtype=np.float64)
    return values[:3], values[3:]


def pose_msg_to_transform(pose: Any) -> np.ndarray:
    """
    Converts a ROS ``geometry_msgs/Pose`` to a 4x4 transform.

    Args:
        pose: An object with ``position.x/y/z`` and ``orientation.x/y/z/w`` fields.
    Returns:
        np.ndarray: The 4x4 float64 transform, its quaternion normalized.
    """
    xyz, quat = pose_msg_to_xyz_quat(pose)
    return xyz_quat_to_transform(xyz, quat)


def transform_to_xyzrpy(T: np.ndarray, degrees: bool = False) -> np.ndarray:
    """
    Splits a 4x4 transform into translation and roll, pitch, yaw (intrinsic Z-Y'-X'' angles, reversed).

    Args:
        T: 4x4 rigid body transform.
        degrees: Report the angles in degrees rather than radians.
    Returns:
        np.ndarray: (6,) x, y, z, roll, pitch, yaw.
    Raises:
        ValueError: If T is not 4x4.
    """
    _check_4x4(T)
    xyzrpy = np.zeros(6)
    xyzrpy[:3] = T[:3, 3]
    xyzrpy[3:] = R.from_matrix(T[:3, :3]).as_euler('ZYX', degrees=degrees)[::-1]
    return xyzrpy


def xyz_2_pixel(xyz: np.ndarray, K: np.ndarray, axis: int = 0) -> np.ndarray:
    """
    Projects camera-frame (RDF) points to pixels as ``K @ X / z``: the full matmul, then the division by depth.

    Args:
        xyz: (N, 3) points for axis 0 or (3, N) for axis 1 (any shape that reshapes to those).
        K: 3x3 camera intrinsic matrix.
        axis: The axis along which the xyz coordinates are stacked.
    Returns:
        np.ndarray: (N, 2) pixel coordinates for axis 0, (2, N) for axis 1.
    Raises:
        ValueError: If axis is not 0 or 1.
    """
    if axis == 0:
        xyz_columns = np.array(xyz).reshape((-1, 3)).T
    elif axis == 1:
        xyz_columns = np.array(xyz).reshape((3, -1))
    else:
        raise ValueError(f"axis must be 0 or 1, got {axis}.")

    pixel = (K @ xyz_columns / xyz_columns[2, :])[:2, :]
    return pixel.T if axis == 0 else pixel


def correct_clock(stamped: np.ndarray, received: np.ndarray, tolerance: float) -> np.ndarray:
    """
    Moves stamps from a clock running apart from the recording computer's onto that computer's clock: fits
    ``received - stamped = offset + drift * (stamped - stamped[0])`` by least squares (one message gives the offset
    alone), taking transport delay as negligible, and applies the fit to each stamp. Times are fitted relative to the
    first stamp, so Decimal stamps keep their nanoseconds.

    Args:
        stamped: Each message's stamp from its own clock (Decimal seconds).
        received: When the recording computer received each message (Decimal seconds).
        tolerance: Most the fit's 99th-percentile residual may be (s); more means the clock jumped mid-recording.
    Returns:
        np.ndarray: The corrected stamps (Decimal seconds, to the nanosecond).
    Raises:
        ValueError: If the two arrays differ in length, or the fit's residuals exceed ``tolerance``.
    """
    if len(stamped) != len(received):
        raise ValueError(f"{len(stamped)} stamps but {len(received)} receive times.")
    if len(stamped) == 0:
        return np.array([], dtype=object)
    since_first: np.ndarray = np.array([float(stamp - stamped[0]) for stamp in stamped])
    behind: np.ndarray = np.array([float(rec - stamp) for rec, stamp in zip(received, stamped)])
    drift, offset = np.polyfit(since_first, behind, 1) if len(stamped) > 1 else (0.0, behind[0])
    shifts: np.ndarray = offset + drift * since_first
    residual: float = float(np.percentile(np.abs(behind - shifts), 99))
    if residual > tolerance:
        raise ValueError(f"The clock fit's 99th-percentile residual is {residual:.3g} s, more than the {tolerance:g} s "
                         "allowed: the clock may have jumped.")
    nanosecond: Decimal = Decimal('1e-9')
    return np.array([stamp + Decimal(float(shift)).quantize(nanosecond) for stamp, shift in zip(stamped, shifts)],
                    dtype=object)
