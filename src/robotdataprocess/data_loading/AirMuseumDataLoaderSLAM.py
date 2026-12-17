from __future__ import annotations

import copy
from .DataLoaderSLAM import DataLoaderSLAM
from .DataParams import DataParams
from decimal import Decimal
import numpy as np
from pathlib import Path
from robotdataprocess import CameraData, CoordinateFrame, ImageData, ImageDataOnDisk, OdometryData, SequentialDataLookupParams, TransformationData, TransformType
from scipy.spatial.transform import Rotation as R
from .SensorCalibration import SensorCalibration
from typing import Optional, Union


class AirMuseumDataLoaderSLAM(DataLoaderSLAM):
    """Dataloader for the AirMuseum dataset."""

    # Depth beyond this is treated as no measurement.
    MAX_VALID_DEPTH_M: float = 1000.0

    # Timestamp matching tolerance (seconds) for ground-truth lookups.
    GT_TIME_TOL: float = 0.1

    CROP_TIMES: dict[str, dict[str, tuple[Decimal, Optional[Decimal]]]] = {
        "Scenario3": {
            "drone": (Decimal('0.0'), None),
            "robotA": (Decimal('0.0'), None),
            "robotB": (Decimal('0.0'), None),
            "robotC": (Decimal('0.0'), None),
        },
        "Scenario4": {
            "drone": (Decimal('0.0'), None),
            "robotA": (Decimal('0.0'), None),
            "robotB": (Decimal('0.0'), None),
            "robotC": (Decimal('0.0'), None),
        },
        "Scenario5": {
            "drone": (Decimal('0.0'), None),
            "robotA": (Decimal('0.0'), None),
            "robotB": (Decimal('0.0'), None),
            "robotC": (Decimal('0.0'), None),
        },
    }

    ROBOT_LEFT_CAM: dict = {
        'drone': 'cam100',
        'robotA': 'cam101',
        'robotB': 'cam101',
        'robotC': 'cam101',
    }
    CAM_ID_TO_CALIB_NAME: dict = {
        'cam100': 'cam0',
        'cam101': 'cam1'
    }
    CAM_ID_TO_BAG_NAME: dict = {
        'cam100': 'cam100_imu.bag',
        'cam101': 'cam101.bag'
    }
    NAME_TO_FRAME_MAP: dict = {
        "drone": CoordinateFrame.FLU,
        "robotA": CoordinateFrame.UFL,
        "robotB": CoordinateFrame.UFL,
        "robotC": CoordinateFrame.FUR
    }

    @staticmethod
    def load_data(dataset_path: str, robot_names: list[str], use_lidar: bool, use_gt_odom: bool,
                  skip_images: bool = False, skip_odom: bool = False, skip_ground_truth: bool = False) -> \
                  tuple[dict[str, DataParams], dict[str, OdometryData]]:
        """Load the AirMuseum dataset using robotdataprocess.

        Loads RGB images, depth images, odometry, and ground truth poses for each
        robot, sets their lookup tolerances, and packages them into DataParams. The
        precomputed depth was run on imagery resized down from this loader's rectified
        resolution, so it's resized back up to match before use.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../Scenario5").
            robot_names: Robots to load data for.
            use_lidar: Unsupported for this dataset; must be False.
            use_gt_odom: Whether to load ground-truth odometry instead of estimated odometry.
            skip_images: Whether to skip loading RGB/depth imagery.
            skip_odom: Whether to skip loading odometry.
            skip_ground_truth: Whether to skip loading ground-truth poses (still loaded if use_gt_odom needs them for pose).

        Returns:
            robot_data: {robot_name: DataParams} for each robot.
            gt_pose_data: {robot_name: OdometryData} for each robot.
        """

        if use_lidar:
            raise ValueError(f"AirMuseum dataset does not include a LiDAR modality!")

        # Reject an unknown dataset version up front, even with no robots to load
        if Path(dataset_path).name not in AirMuseumDataLoaderSLAM.CROP_TIMES:
            raise KeyError(Path(dataset_path).name)

        robot_data: dict[str, DataParams] = {}
        gt_pose_data: dict[str, OdometryData] = {}
        for robot_name in robot_names:

            # Calibration, plus the cameras undistortion and the ORB-SLAM3 re-targeting need
            calibration, cam_data_left, cam_data_right, R_rectify_left, H_I_to_O = \
                AirMuseumDataLoaderSLAM._load_cameras(dataset_path, robot_name)

            left_image_data, depth_data = None, None
            if not skip_images:
                left_image_data, depth_data = AirMuseumDataLoaderSLAM._load_images(
                    dataset_path, robot_name, cam_data_left, cam_data_right)

            odom_data = None
            if not skip_odom and not use_gt_odom:
                odom_data = AirMuseumDataLoaderSLAM._load_estimated_odometry(
                    dataset_path, robot_name, R_rectify_left, H_I_to_O)

            # Still needed even when skip_ground_truth if use_gt_odom is feeding pose below.
            ground_truth = None
            if not skip_ground_truth or (use_gt_odom and not skip_odom):
                ground_truth = AirMuseumDataLoaderSLAM._load_ground_truth(dataset_path, robot_name)

            # =============================== Set lookup tolerances ===============================
            if not skip_images:
                left_image_data.set_lookup_params(SequentialDataLookupParams(time_tol=0.025))
                depth_data.set_lookup_params(SequentialDataLookupParams(time_tol=0.025))

            # A ground-truth pose source is a copy, as the ground truth gets its own lookup params below
            if skip_odom:
                pose: Optional[OdometryData] = None
            else:
                pose = copy.deepcopy(ground_truth) if use_gt_odom else odom_data
                pose.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=10000.0))

            # =============================== Package into DataParams for ROMAN ===============================
            robot_data[robot_name] = DataParams(
                _img_data=left_image_data,
                _depth_data=depth_data,
                _pose_data=pose,
                calibration=calibration,
                dt=1/6,
                _lidar_data=None,
            )
            if not skip_ground_truth:
                ground_truth.set_lookup_params(
                    SequentialDataLookupParams(interp=True, time_tol=AirMuseumDataLoaderSLAM.GT_TIME_TOL))
                gt_pose_data[robot_name] = ground_truth
            print(f"Loaded data for {robot_name} from {Path(dataset_path) / 'data' / robot_name}...")

        return robot_data, gt_pose_data

    @staticmethod
    def get_calibration(dataset_path: str, robot: str) -> SensorCalibration:
        """
        Camera model and extrinsics for one AirMuseum robot, from its Kalibr calibration only. The camera
        model is the rectified left camera's, i.e. the one its undistorted, rectified images have.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../Scenario5").
            robot: Robot name (e.g. "robotA").
        Returns:
            SensorCalibration: The robot's calibration.
        """
        return AirMuseumDataLoaderSLAM._load_cameras(dataset_path, robot)[0]

    @staticmethod
    def get_gt_pose(dataset_path: str, robot: str) -> OdometryData:
        """
        Ground truth poses for one AirMuseum robot: the IMU's pose in a FLU world frame, cropped.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../Scenario5").
            robot: Robot name (e.g. "robotA").
        Returns:
            OdometryData: The robot's cropped ground-truth trajectory, with its lookup params set.
        """
        ground_truth: OdometryData = AirMuseumDataLoaderSLAM._load_ground_truth(dataset_path, robot)
        ground_truth.set_lookup_params(
            SequentialDataLookupParams(interp=True, time_tol=AirMuseumDataLoaderSLAM.GT_TIME_TOL))
        return ground_truth

    @staticmethod
    def load_sensor_streams(dataset_path: str, robot: str, use_lidar: bool, use_gt_odom: bool,
                            skip_images: bool = False, skip_odom: bool = False) -> \
                            tuple[Optional[ImageDataOnDisk], Optional[ImageDataOnDisk], None, Optional[OdometryData]]:
        """
        Raw robotdataprocess sensor streams for one AirMuseum robot: the undistorted, rectified left
        image and its depth, plus odometry (the ground truth when use_gt_odom), all cropped.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../Scenario5").
            robot: Robot name (e.g. "robotA").
            use_lidar: Unsupported for this dataset; must be False.
            use_gt_odom: Whether to return the ground truth as odometry instead of the estimate.
            skip_images: Whether to skip loading the left image and depth; both are then None.
            skip_odom: Whether to skip loading odometry; odom is then None.
        Returns:
            tuple: (left, depth, None, odom).
        """
        if use_lidar:
            raise ValueError(f"AirMuseum dataset does not include a LiDAR modality!")

        _, cam_data_left, cam_data_right, R_rectify_left, H_I_to_O = \
            AirMuseumDataLoaderSLAM._load_cameras(dataset_path, robot)
        left_image_data, depth_data = None, None
        if not skip_images:
            left_image_data, depth_data = AirMuseumDataLoaderSLAM._load_images(
                dataset_path, robot, cam_data_left, cam_data_right)

        odom: Optional[OdometryData] = None
        if not skip_odom:
            odom = AirMuseumDataLoaderSLAM._load_ground_truth(dataset_path, robot) if use_gt_odom else \
                AirMuseumDataLoaderSLAM._load_estimated_odometry(dataset_path, robot, R_rectify_left, H_I_to_O)
        return left_image_data, depth_data, None, odom

    @staticmethod
    def _camera_names(robot: str) -> tuple[str, str, str, str]:
        """(left camera id, right camera id, left calibration name, right calibration name) for a robot."""
        left_cam_id: str = AirMuseumDataLoaderSLAM.ROBOT_LEFT_CAM[robot]
        right_cam_id: str = 'cam101' if left_cam_id == 'cam100' else 'cam100'
        return (left_cam_id, right_cam_id, AirMuseumDataLoaderSLAM.CAM_ID_TO_CALIB_NAME[left_cam_id],
                AirMuseumDataLoaderSLAM.CAM_ID_TO_CALIB_NAME[right_cam_id])

    @staticmethod
    def _crop_times(dataset_path: str, robot: str) -> tuple[Decimal, Optional[Decimal]]:
        """The (start, end) a robot's streams are cropped to in this dataset version."""
        return AirMuseumDataLoaderSLAM.CROP_TIMES[Path(dataset_path).name][robot]

    @staticmethod
    def _load_cameras(dataset_path: str, robot: str) -> \
            tuple[SensorCalibration, CameraData, CameraData, np.ndarray, TransformationData]:
        """
        Reads one robot's Kalibr calibration once, for everything that needs it. The left camera's
        rectification R is read here, before undistortion resets it to identity, since re-targeting the
        ORB-SLAM3 estimate needs it regardless of whether images are loaded.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../Scenario5").
            robot: Robot name (e.g. "robotA").
        Returns:
            tuple: (calibration, left camera, right camera, left rectification R, H_I_to_O).
        """
        _, _, left_calib_name, right_calib_name = AirMuseumDataLoaderSLAM._camera_names(robot)
        calib_path: Path = Path(dataset_path).parent / 'sensors' / (robot + "_cameras_calib.yaml")

        # Load stereo intrinstics
        cam_data_left, cam_data_right = CameraData.from_kalibr_stereo(calib_path, left_calib_name, right_calib_name,
                                                                      alpha=0.0)
        R_rectify_left: np.ndarray = cam_data_left.get_R()

        # Load and calculate T_IMU_CAMERA
        H_O_to_I = TransformationData.from_kalibr(calib_path, left_calib_name, "T_cam_imu", CoordinateFrame.FLU)
        local_axes_correction = TransformationData(
            H_O_to_I.child_frame_id, H_O_to_I.child_frame_id, np.zeros(3),
            R.from_matrix(CoordinateFrame.get_rotation(CoordinateFrame.FLU, AirMuseumDataLoaderSLAM.NAME_TO_FRAME_MAP[robot])).as_quat(),
            H_O_to_I.frame)
        H_O_to_I = H_O_to_I.apply_transformation_right_side(local_axes_correction) # Updates local axes from default to FLU

        # Calculate T_OPT_TO_FLU (Should be called T_CAMERA_IMU)
        H_I_to_O = H_O_to_I.invert()

        # The rectified model undistort_imagery_stereo leaves the left camera with: P's intrinsics, no distortion
        camera: CameraData = CameraData.from_K_mono('camera', cam_data_left.width, cam_data_left.height,
                                                    cam_data_left.P[:3, :3], np.zeros_like(cam_data_left.D))
        calibration: SensorCalibration = SensorCalibration(_camera=camera,
                                                           T_OPT_to_FLU=H_O_to_I.as_matrix(),
                                                           T_O_to_OPT=H_I_to_O.as_matrix())
        return calibration, cam_data_left, cam_data_right, R_rectify_left, H_I_to_O

    @staticmethod
    def _load_images(dataset_path: str, robot: str, cam_data_left: CameraData,
                     cam_data_right: CameraData) -> tuple[ImageDataOnDisk, ImageDataOnDisk]:
        """
        One robot's undistorted, rectified left image and its depth, cropped. The precomputed depth was
        run on imagery resized down from the rectified resolution, so it's resized back up to match.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../Scenario5").
            robot: Robot name (e.g. "robotA").
            cam_data_left: The left camera, from _load_cameras; undistortion rectifies it in place.
            cam_data_right: The right camera, from _load_cameras.
        Returns:
            tuple: (left image, depth).
        """
        left_cam_id, right_cam_id, left_calib_name, _ = AirMuseumDataLoaderSLAM._camera_names(robot)
        input_path: Path = Path(dataset_path) / "data" / robot
        start, end = AirMuseumDataLoaderSLAM._crop_times(dataset_path, robot)

        # Load the Camera images along with depth
        left_image_data = ImageDataOnDisk.from_ros1_bag(input_path / AirMuseumDataLoaderSLAM.CAM_ID_TO_BAG_NAME[left_cam_id],
                                                        f'/{robot}/{left_cam_id}/image_raw')
        right_image_data = ImageDataOnDisk.from_ros1_bag(input_path / AirMuseumDataLoaderSLAM.CAM_ID_TO_BAG_NAME[right_cam_id],
                                                         f'/{robot}/{right_cam_id}/image_raw')
        depth_data = ImageDataOnDisk.from_npy_files(Path(dataset_path) / "results" / "Fast-FoundationStereo" / robot / "depth",
                                                    left_calib_name)
        assert left_image_data.encoding == right_image_data.encoding, "Left/Right image encodings must match!"
        assert left_image_data.encoding == ImageData.ImageEncoding.Mono8, "Expected AirMuseum imagery to be Mono8"

        # Align timestamps with the IMU's timestamps
        CameraData.align_ImageData_and_CameraData_to_imu_ts([left_image_data], cam_data_left)
        CameraData.align_ImageData_and_CameraData_to_imu_ts([right_image_data], cam_data_right)

        # Get only synced images, then undistort.
        ImageDataOnDisk.crop_to_matched(left_image_data, right_image_data, Decimal('0.01'))
        ImageDataOnDisk.undistort_imagery_stereo(left_image_data, right_image_data, cam_data_left, cam_data_right)

        # No matching needed against depth_data: there's always a depth frame for
        # every left image frame. Just resize depth to match the rectified resolution.
        depth_data.resize(cam_data_left.height, cam_data_left.width)
        depth_data.set_above_threshold_to_zero(AirMuseumDataLoaderSLAM.MAX_VALID_DEPTH_M)

        # Crop the defined start/end boundaries
        left_image_data.crop_data(start, end)
        right_image_data.crop_data(start, end)
        depth_data.crop_data(start, end)

        # NOTE: Depth skips its alignment, synching, and undistorting as that was already done for it.
        return left_image_data, depth_data

    @staticmethod
    def _load_estimated_odometry(dataset_path: str, robot: str, R_rectify_left: np.ndarray,
                                 H_I_to_O: TransformationData) -> OdometryData:
        """
        One robot's estimated odometry, cropped. Both sources end up as the IMU's pose in a FLU world frame,
        matching the ground truth, so either can feed the same T_O_to_OPT post-multiply downstream.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../Scenario5").
            robot: Robot name (e.g. "robotA").
            R_rectify_left: The left camera's rectification, from _load_cameras.
            H_I_to_O: The IMU -> camera optical transform, from _load_cameras.
        Returns:
            OdometryData: The estimate.
        """
        results_path: Path = Path(dataset_path) / "results"
        if robot == "drone":
            # The drone's bursty IMU crashes ORB-SLAM3's preintegration, so it uses
            # OpenVINS, whose estimate is already the IMU's pose in a FLU world frame.
            odom_data = OdometryData.from_txt(results_path / 'OpenVINS' / robot / 'ov_estimate.txt',
                                              "world", "imu", CoordinateFrame.FLU, True, [0, 5, 6, 7, 4, 1, 2, 3])
            odom_data.redefine_local_axes(AirMuseumDataLoaderSLAM.NAME_TO_FRAME_MAP[robot], CoordinateFrame.FLU)
        else:
            odom_data = OdometryData.from_tum(results_path / 'ORB-SLAM3' / robot / f'f_airmuseum_{robot}_rgbd_inertial.txt',
                                              "world", "imu", CoordinateFrame.RDF)

            # Convert to FLU frame
            odom_data.to_coordinate_frame(CoordinateFrame.FLU, transform_type=TransformType.ROTATION)

            # Now frame is FLU but local frame is RDF (optical) since this is pose of the camera.
            # Re-target odom_data from "pose of rectified camera" to "pose of IMU" via H_I_to_OR = H_I_to_O @ T_O_to_OR.
            T_O_to_OR = TransformationData(
                H_I_to_O.child_frame_id, H_I_to_O.child_frame_id + 'R', np.zeros(3),
                R.from_matrix(R_rectify_left.T).as_quat(), H_I_to_O.frame)
            H_I_to_OR = H_I_to_O.apply_transformation_right_side(T_O_to_OR)
            odom_data.apply_transformation_right_side(H_I_to_OR.invert().as_matrix())

        odom_data.crop_data(*AirMuseumDataLoaderSLAM._crop_times(dataset_path, robot))
        return odom_data

    @staticmethod
    def _load_ground_truth(dataset_path: str, robot: str) -> OdometryData:
        """One robot's ground-truth trajectory as robotdataprocess OdometryData: the IMU's pose in FLU, cropped."""
        ground_truth = OdometryData.from_txt(Path(dataset_path) / "data" / robot / "body_stamped_groundtruth.txt",
                                             'world', 'imu', CoordinateFrame.NONE, True, [0, 1, 2, 3, 7, 4, 5, 6])
        ground_truth.redefine_local_axes(AirMuseumDataLoaderSLAM.NAME_TO_FRAME_MAP[robot], CoordinateFrame.FLU)
        ground_truth.crop_data(*AirMuseumDataLoaderSLAM._crop_times(dataset_path, robot))
        return ground_truth

    @staticmethod
    def get_path(dataset_ver: str, data_dir: Union[str, Path]) -> Path:
        """See DataLoaderSLAM.get_path."""
        return Path(data_dir) / "AirMuseum_dataset" / dataset_ver
