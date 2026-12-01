from datetime import datetime, timezone
from decimal import Decimal
import re
from typing import Optional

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
