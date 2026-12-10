from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from robotdataprocess import ImageData, LiDARData, PathData
from .SensorCalibration import SensorCalibration
from typing import Optional, Tuple


@dataclass
class DataParams:
    """
    Container for one robot's pre-loaded data, as built by a DataLoaderSLAM subclass.

    Provides the same public API that downstream code expects:
        - load_img_data() -> ImageData
        - load_depth_data() -> ImageData
        - load_pose_data() -> PathData (odometry poses; post-multiply calibration.T_O_to_OPT for camera poses)
        - .dt, .time_range, .time_params
        - .calibration: the robot's camera model(s) and extrinsics (see SensorCalibration)
    """

    _img_data: Optional[ImageData]
    _depth_data: Optional[ImageData]
    _pose_data: Optional[PathData]
    calibration: SensorCalibration
    dt: float = 1 / 6
    time_params: Optional[dict] = None
    _time_range: Optional[Tuple[float, float]] = None
    _lidar_data: Optional[LiDARData] = None

    def load_img_data(self) -> ImageData:
        return self._img_data

    def load_depth_data(self) -> ImageData:
        if self._depth_data is None:
            raise ValueError("No depth data loaded. Provide depth data or use LiDAR instead.")
        return self._depth_data

    def load_lidar_data(self) -> 'LiDARData':
        if self._lidar_data is None:
            raise ValueError("No LiDAR data loaded. Provide LiDAR data or use depth instead.")
        return self._lidar_data

    def load_pose_data(self) -> PathData:
        return self._pose_data

    @cached_property
    def time_range(self) -> Optional[Tuple[float, float]]:
        return self._time_range
