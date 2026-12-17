from datetime import datetime, timezone
from decimal import Decimal
import math
import re
from typing import Any, Optional, Tuple

NS_PER_SEC: int = 10**9


def iso8601_utc_to_decimal(time_str: str) -> Decimal:
    """
    Converts a UTC ISO-8601 time (e.g. ``2024-03-10T00:00:00.25Z``) to Unix epoch seconds, keeping every
    fractional digit exactly. Surrounding whitespace is ignored.

    Args:
        time_str (str): Time in the form ``YYYY-MM-DDThh:mm:ss[.f...]Z``.
    Returns:
        Decimal: Seconds since the Unix epoch.
    Raises:
        ValueError: If ``time_str`` is not in that form (e.g. has a UTC offset or no timezone) or is not a
            real date and time.
    """
    match: Optional[re.Match] = re.fullmatch(r'(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(\.\d+)?Z', time_str.strip())
    if match is None:
        raise ValueError(f"Time {time_str!r} must be UTC in the form YYYY-MM-DDThh:mm:ss[.f]Z.")
    whole_seconds: int = int(datetime.strptime(match.group(1), '%Y-%m-%dT%H:%M:%S')
                             .replace(tzinfo=timezone.utc).timestamp())
    return Decimal(whole_seconds) + Decimal(match.group(2) or '0')


def ros_stamp_to_ns(stamp: Any) -> int:
    """
    Converts a ROS ``builtin_interfaces/Time`` stamp (rclpy, rospy or rosbags) to exact integer nanoseconds.

    Args:
        stamp: An object with integer ``sec`` and ``nanosec`` fields.
    Returns:
        int: Nanoseconds since the stamp's epoch.
    Raises:
        ValueError: If ``nanosec`` is outside [0, 1e9).
    """
    if not 0 <= stamp.nanosec < NS_PER_SEC:
        raise ValueError(f"Stamp nanosec {stamp.nanosec} is outside [0, {NS_PER_SEC}).")
    return int(stamp.sec) * NS_PER_SEC + int(stamp.nanosec)


def ros_stamp_to_sec(stamp: Any) -> float:
    """
    Converts a ROS ``builtin_interfaces/Time`` stamp to the float seconds nearest its exact time.

    Args:
        stamp: An object with integer ``sec`` and ``nanosec`` fields.
    Returns:
        float: Seconds since the stamp's epoch, correctly rounded.
    Raises:
        ValueError: If ``nanosec`` is outside [0, 1e9).
    """
    return ros_stamp_to_ns(stamp) / NS_PER_SEC


def sec_to_stamp(t: float) -> Tuple[int, int]:
    """
    The ROS stamp nearest a float time, ros_stamp_to_sec's inverse.

    Args:
        t (float): Seconds since the epoch.
    Returns:
        Tuple[int, int]: (sec, nanosec), with nanosec in [0, 1e9) and rounded to the nearest nanosecond.
    """
    sec: int = math.floor(t)
    nanosec: int = round((t - sec) * NS_PER_SEC)
    if nanosec == NS_PER_SEC:
        return sec + 1, 0
    return sec, nanosec
