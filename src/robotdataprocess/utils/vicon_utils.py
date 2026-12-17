from decimal import Decimal
from pathlib import Path
import re
from .time_utils import iso8601_utc_to_decimal
from typing import Optional, Tuple, Union
import xml.etree.ElementTree as ET


def read_vicon_capture_times(xcp_path: Union[Path, str], utc_offset_h: int) -> Tuple[Decimal, Decimal]:
    """
    Reads when a Vicon Tracker capture started and ended from its .xcp file, whose every camera holds a
    ``<Capture START_TIME=... END_TIME=...>`` in the VICON PC's local standard time, to the millisecond.

    NOTE: This function has not been human-verified yet.

    Args:
        xcp_path (Path | str): Path to the capture's .xcp file.
        utc_offset_h (int): The VICON PC's standard-time UTC offset in hours (e.g. -5 for EST).
    Returns:
        Tuple[Decimal, Decimal]: The capture's (start, end) in Unix epoch seconds.
    Raises:
        ValueError: If the file has no Capture, its cameras' captures differ, or a time is not in Tracker's
            'YYYY-MM-DD hh:mm:ss.fff ST' form.
    """
    spans: set = {(c.get('START_TIME'), c.get('END_TIME')) for c in ET.parse(str(xcp_path)).getroot().iter('Capture')}
    if not spans:
        raise ValueError(f"{xcp_path} has no Capture, so its capture times are unknown.")
    if len(spans) > 1:
        raise ValueError(f"The cameras in {xcp_path} disagree on the capture's times: {sorted(spans)}.")
    start, end = spans.pop()
    return _local_standard_to_utc(start, utc_offset_h), _local_standard_to_utc(end, utc_offset_h)


def _local_standard_to_utc(time_str: str, utc_offset_h: int) -> Decimal:
    """ 
    Converts Tracker's 'YYYY-MM-DD hh:mm:ss.fff ST' local standard time to Unix epoch seconds, exactly. 
    
    NOTE: This function has not been human-verified yet.
    """
    match: Optional[re.Match] = re.fullmatch(r'(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}(\.\d+)?) ST', time_str)
    if match is None:
        raise ValueError(f"Capture time {time_str!r} is not in the form 'YYYY-MM-DD hh:mm:ss.fff ST'.")
    return iso8601_utc_to_decimal(f"{match.group(1)}T{match.group(2)}Z") - Decimal(utc_offset_h * 3600)
