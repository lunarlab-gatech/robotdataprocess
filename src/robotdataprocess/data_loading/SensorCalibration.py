from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import numpy as np
from robotdataprocess import CameraData
from typing import Optional


class CameraType(Enum):
    """Which of a robot's cameras a camera model belongs to."""
    RGB = "rgb"
    DEPTH = "depth"


@dataclass
class SensorCalibration:
    """
    One robot's camera model(s) and extrinsics: everything a dataloader knows about a robot
    besides its recorded streams.

    Attributes:
        _camera: The RGB camera model; read it through get_cam_params.
        T_OPT_to_GTF: 4x4 pose of the ground-truth frame (z-up FLU) in the camera optical frame, post-multiplied
            onto camera poses to give the poses compared against ground truth.
        T_O_to_OPT: 4x4 pose of the camera optical frame in the odometry child frame, post-multiplied onto
            odometry poses to give camera poses, or None if the dataset's odometry is not post-multiplied.
        T_base_lidar: 4x4 base (FLU) <- LiDAR transform, or None without a LiDAR.
        _depth_camera: The depth camera model, or None when depth shares the RGB camera's model
            (e.g. depth aligned to RGB); read it through get_cam_params, which applies this fallback.
    """
    _camera: CameraData
    T_OPT_to_GTF: np.ndarray
    T_O_to_OPT: Optional[np.ndarray] = None
    T_base_lidar: Optional[np.ndarray] = None
    _depth_camera: Optional[CameraData] = None

    def get_cam_params(self, camera: CameraType) -> CameraData:
        """
        The camera model of one of the robot's cameras.

        Args:
            camera: Which camera's model to return.
        Returns:
            CameraData: The RGB model for RGB; for DEPTH, the depth model, which is the RGB model
                when _depth_camera is None (depth shares the RGB camera's model).
        """
        if camera == CameraType.DEPTH and self._depth_camera is not None:
            return self._depth_camera
        return self._camera

    def camera_pose(self, odom_pose: np.ndarray) -> np.ndarray:
        """
        The camera optical frame's pose given the odometry child frame's.

        Args:
            odom_pose: 4x4 pose of the odometry child frame.
        Returns:
            np.ndarray: odom_pose with T_O_to_OPT post-multiplied, or odom_pose itself when there is no extrinsic.
        """
        if self.T_O_to_OPT is None:
            return odom_pose
        return odom_pose @ self.T_O_to_OPT
