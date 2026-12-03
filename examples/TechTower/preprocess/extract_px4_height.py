from pathlib import Path
import numpy as np
from pyulog import ULog


def main():
    data_path = Path('/media/dbutterfield3/T73/TechTower_Dataset/V1.3/data')
    ulog_path = data_path / 'mg_thunderstrike_f1203_1454' / 'px4' / 'px4_log_2026-12-03_f1203_1454.ulg'
    csv_path = data_path / 'Thunderstrike_height_above_ground.csv'

    ulog = ULog(str(ulog_path))

    # Offset from PX4 boot time to UTC, from the GPS fixes that have a UTC time
    gps = ulog.get_dataset('vehicle_gps_position').data
    has_utc = gps['time_utc_usec'] > 0
    utc_sample_us = gps['timestamp'][has_utc].astype(np.int64) + gps['timestamp_time_relative'][has_utc]
    utc_minus_boot_us = np.median(gps['time_utc_usec'][has_utc].astype(np.int64) - utc_sample_us)

    # The EKF's rangefinder-based height above the ground
    lpos = ulog.get_dataset('vehicle_local_position').data
    if not np.all(lpos['dist_bottom_valid']):
        raise ValueError(f"{ulog_path} has invalid dist_bottom samples.")
    utc_s = (lpos['timestamp'].astype(np.int64) + utc_minus_boot_us) / 1e6
    np.savetxt(csv_path, np.column_stack([utc_s, lpos['dist_bottom']]), delimiter=',', fmt=['%.6f', '%.4f'],
               header='utc_s,height_above_ground_m', comments='')
    print(f"Wrote {len(utc_s)} heights from {utc_s[0]:.3f} to {utc_s[-1]:.3f} to {csv_path}")


if __name__ == '__main__':
    main()
