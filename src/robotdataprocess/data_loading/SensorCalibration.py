from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import numpy as np
from robotdataprocess import CameraData, PathData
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
        T_OPT_to_FLU: 4x4 pose in the camera optical frame of the frame the algorithm runs in: any frame whose axes
            are FLU (z up when the robot is level), so gravity constrains its submaps; post-multiplied onto camera
            poses.
        T_O_to_OPT: 4x4 pose of the camera optical frame in the odometry child frame, post-multiplied onto
            odometry poses to give camera poses, or None if the dataset's odometry is not post-multiplied.
        T_base_lidar: 4x4 base (FLU) <- LiDAR transform, or None without a LiDAR.
        _depth_camera: The depth camera model, or None when depth shares the RGB camera's model
            (e.g. depth aligned to RGB); read it through get_cam_params, which applies this fallback.
        T_FLU_to_GTF: 4x4 pose in the FLU frame of the frame the ground truth describes, or None when the ground
            truth describes the FLU frame itself; see ground_truth_in_flu.
    """
    _camera: CameraData
    T_OPT_to_FLU: np.ndarray
    T_O_to_OPT: Optional[np.ndarray] = None
    T_base_lidar: Optional[np.ndarray] = None
    _depth_camera: Optional[CameraData] = None
    T_FLU_to_GTF: Optional[np.ndarray] = None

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

    def ground_truth_in_flu(self, gt: PathData) -> PathData:
        """
        Moves ground truth onto the FLU frame, in place, so it compares directly with the algorithm's poses: each pose
        of the ground-truth frame is right-multiplied by inv(T_FLU_to_GTF).

        Args:
            gt: The robot's ground-truth trajectory, of the frame T_FLU_to_GTF poses.
        Returns:
            PathData: gt itself, converted, or untouched when T_FLU_to_GTF is None.
        """
        if self.T_FLU_to_GTF is not None:
            gt.apply_transformation_right_side(np.linalg.inv(self.T_FLU_to_GTF))
        return gt
