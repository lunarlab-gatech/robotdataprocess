from pathlib import Path
import numpy as np
from pyulog import ULog
from typing import Dict


def main() -> None:
    dataset_path: Path = Path('/media/dbutterfield3/T73/Constellation_Dataset/V1.3')
    ulog_path: Path = (dataset_path / 'data' / 'mg_thunderstrike_f1203_1454' / 'px4'
                       / 'px4_log_2026-12-03_f1203_1454.ulg')
    csv_path: Path = dataset_path / 'results' / 'robotdataprocess' / 'Thunderstrike_height_above_ground.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Parse the whole log; each topic becomes a dataset of numpy arrays, one per message field
    ulog: ULog = ULog(str(ulog_path))

    # Get all vehicle_gps_position messages
    gps: Dict[str, np.ndarray] = ulog.get_dataset('vehicle_gps_position').data

    # Find the flight controller boot time by estimating it across all gps messages
    has_utc: np.ndarray = gps['time_utc_usec'] > 0
    boot_clock_time: np.ndarray = (gps['timestamp'][has_utc].astype(np.int64)
                                   + gps['timestamp_time_relative'][has_utc]) / 1e6
    flight_controller_boot_time_utc: float = float(np.median(gps['time_utc_usec'][has_utc] / 1e6 - boot_clock_time))

    # PX4's onboard position estimate; its dist_bottom field is the distance to the ground below, from the rangefinder
    pos: Dict[str, np.ndarray] = ulog.get_dataset('vehicle_local_position').data

    # Stop rather than silently write a bad height if PX4 flagged any sample as invalid
    if not np.all(pos['dist_bottom_valid']):
        raise ValueError(f"{ulog_path} has invalid dist_bottom samples.")

    # Each sample's boot time moved onto UTC with the offset
    utc_s: np.ndarray = pos['timestamp'] / 1e6 + flight_controller_boot_time_utc

    # Two columns, UTC seconds (6 decimals = us) and height above ground in m (4 decimals = 0.1 mm), with a plain
    # header line (comments='' stops numpy prefixing it with '# ')
    np.savetxt(csv_path, np.column_stack([utc_s, pos['dist_bottom']]), delimiter=',', fmt=['%.6f', '%.4f'],
               header='utc_s,height_above_ground_m', comments='')
    print(f"Wrote {len(utc_s)} heights from {utc_s[0]:.3f} to {utc_s[-1]:.3f} to {csv_path}.")


if __name__ == '__main__':
    main()
