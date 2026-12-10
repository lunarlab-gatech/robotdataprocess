from __future__ import annotations

from .DataLoaderSLAM import DataLoaderSLAM
import numpy as np
from robotdataprocess import CameraData, CoordinateFrame, TransformationData
from scipy.spatial.transform import Rotation as R
from .SensorCalibration import SensorCalibration


class Go2DataLoaderSLAM(DataLoaderSLAM):
    """Calibration for the robots the live Go2 pipeline maps, which have no dataset on disk.

    The extrinsic is read from a Kalibr camchain-imucam file exactly as AirMuseumDataLoaderSLAM reads
    its own; the one addition is the IMU -> base offset, since these robots' odometry poses a base
    rather than the IMU. Intrinsics are not read here: they come from the camera driver at runtime.
    """

    # Kalibr's camera block in a camchain-imucam file.
    CAM_NAME: str = 'cam0'

    # Each robot's IMU axes, as in AirMuseumDataLoaderSLAM.NAME_TO_FRAME_MAP.
    NAME_TO_FRAME_MAP: dict = {
        'Go2': CoordinateFrame.FLU,
        'Thunderstrike': CoordinateFrame.FLU,
    }

    # Where the IMU sits in the base its robot's odometry poses (base <- IMU, no rotation).
    BASE_TO_IMU_TRANSLATION: dict = {
        'Go2': np.array([-0.02557, 0.0, 0.04232]),  # go2_description URDF imu_joint; /Go2/odom poses base_link
        'Thunderstrike': np.zeros(3),  # its "IMU" is camera0_link, the base its odometry already poses
    }

    @staticmethod
    def get_calibration(calib_path: str, robot: str, camera: CameraData) -> SensorCalibration:
        """
        One live robot's calibration: the camera driver's model, and the extrinsic from its Kalibr file.

        Args:
            calib_path: The robot's Kalibr camchain-imucam YAML.
            robot: Robot name (e.g. "Go2").
            camera: The camera driver's model, shared by RGB and depth (depth is aligned to color).
        Returns:
            SensorCalibration: The robot's calibration, with no LiDAR.
        """
        H_O_to_B, H_B_to_O = Go2DataLoaderSLAM.get_extrinsics(calib_path, robot)
        return SensorCalibration(_camera=camera, T_OPT_to_GTF=H_O_to_B.as_matrix(),
                                 T_O_to_OPT=H_B_to_O.as_matrix())

    @staticmethod
    def get_extrinsics(calib_path: str, robot: str) -> tuple[TransformationData, TransformationData]:
        """
        One robot's camera <-> odometry-base extrinsic, from its Kalibr camchain-imucam file.

        Args:
            calib_path: The robot's Kalibr camchain-imucam YAML.
            robot: Robot name (e.g. "Go2").
        Returns:
            tuple: (camera optical <- base (FLU), base (FLU) <- camera optical).
        """
        # Load and calculate T_IMU_CAMERA, as AirMuseumDataLoaderSLAM._load_cameras does
        H_O_to_I = TransformationData.from_kalibr(calib_path, Go2DataLoaderSLAM.CAM_NAME, "T_cam_imu", CoordinateFrame.FLU)
        local_axes_correction = TransformationData(
            H_O_to_I.child_frame_id, H_O_to_I.child_frame_id, np.zeros(3),
            R.from_matrix(CoordinateFrame.get_rotation(CoordinateFrame.FLU, Go2DataLoaderSLAM.NAME_TO_FRAME_MAP[robot])).as_quat(),
            H_O_to_I.frame)
        H_O_to_I = H_O_to_I.apply_transformation_right_side(local_axes_correction) # Updates local axes from default to FLU

        # Move from the IMU to the base the odometry poses
        H_I_to_B = TransformationData(H_O_to_I.child_frame_id, 'base_link', -Go2DataLoaderSLAM.BASE_TO_IMU_TRANSLATION[robot],
                                      np.array([0.0, 0.0, 0.0, 1.0]), H_O_to_I.frame)
        H_O_to_B = H_O_to_I.apply_transformation_right_side(H_I_to_B)
        return H_O_to_B, H_O_to_B.invert()
