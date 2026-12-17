from __future__ import annotations

from .DataLoaderSLAM import DataLoaderSLAM
from .DataParams import DataParams
from decimal import Decimal
import numpy as np
from pathlib import Path
from robotdataprocess import CameraData, CoordinateFrame, ImageData, ImageDataOnDisk, LiDARData, OdometryData, SequentialDataLookupParams, TransformationData, TransformType
from scipy.spatial.transform import Rotation as R
from .SensorCalibration import SensorCalibration
from typing import Optional, Union


class HerculesDataLoaderSLAM(DataLoaderSLAM):
    """Dataloader for the HERCULES dataset."""

    CROP_TIMES: dict[str, dict[str, tuple[Decimal, Optional[Decimal]]]] = {
        "V2.4.C": {
            "Husky1": (Decimal('0.0'), Decimal('382.85')),
            "Husky2": (Decimal('0.0'), Decimal('390.90')),
            "Drone1": (Decimal('0.0'), Decimal('1100.00')),
            "Drone2": (Decimal('0.0'), Decimal('1190.35')),
        },
        "V2.3.AP": {
            "Husky1": (Decimal('0.0'), Decimal('772.15')),
            "Husky2": (Decimal('0.0'), Decimal('741.45')),
            "Drone1": (Decimal('0.0'), Decimal('1121.80')),
            "Drone2": (Decimal('0.0'), Decimal('1193.80')),
        },
        "V2.3.AC": {
            "Husky1": (Decimal('0.0'), Decimal('1125.00')),
            "Husky2": (Decimal('0.0'), Decimal('1118.80')),
            "Drone1": (Decimal('0.0'), Decimal('1025.50')),
            "Drone2": (Decimal('0.0'), Decimal('892.60')),
        },
        "V2.3.C": {
            "Husky1": (Decimal('0.0'), Decimal('4105.00')),
            "Husky2": (Decimal('0.0'), Decimal('4105.00')),
            "Drone1": (Decimal('0.0'), Decimal('4105.00')),
            "Drone2": (Decimal('0.0'), Decimal('4105.00')),
        },
        "V2.4.F": {
            "Husky1": (Decimal('35.05'), Decimal('575.55')),
            "Husky2": (Decimal('34.60'), Decimal('762.35')),
            "Drone1": (Decimal('27.45'), Decimal('898.10')),
            "Drone2": (Decimal('31.50'), Decimal('906.85')),
        },
        "SmallTownSequence": {
            "Husky1": (Decimal('0.0'), None),
            "Husky2": (Decimal('0.0'), None),
            "Drone1": (Decimal('0.0'), None),
            "Drone2": (Decimal('0.0'), None),
        },
    }

    K: list[float] = [376, 0, 376,
                      0, 376, 240,
                      0, 0, 1]
    D: list[float] = [0, 0, 0, 0]
    WIDTH: int = 752
    HEIGHT: int = 480

    T_OPT_TO_FLU: dict[str, np.ndarray] = {
        "Husky1": np.array([-0.0, -1.0, -0.0, 0.055,
                            -0.0, -0.0, -1.0, 0.85,
                             1.0,  0.0,  0.0, 0.0,
                             0.0,  0.0,  0.0, 1.0]).reshape(4, 4),
        "Husky2": np.array([-0.0, -1.0, -0.0, 0.055,
                            -0.0, -0.0, -1.0, 0.85,
                             1.0,  0.0,  0.0, 0.0,
                             0.0,  0.0,  0.0, 1.0]).reshape(4, 4),
        "Drone1": np.array([-0.0, -1.0, -0.0, 0.055,
                             0.17364817766693036, -0.0, -0.9848077530122082, -0.2577384127858673,
                             0.9848077530122081,  0.0,  0.17364817766693036, -0.30995307802088673,
                             0.0, 0.0, 0.0, 1.0]).reshape(4, 4),
        "Drone2": np.array([-0.0, -1.0, -0.0, 0.055,
                             0.17364817766693036, -0.0, -0.9848077530122082, -0.2577384127858673,
                             0.9848077530122081,  0.0,  0.17364817766693036, -0.30995307802088673,
                             0.0, 0.0, 0.0, 1.0]).reshape(4, 4),
    }

    T_O_TO_OPT: dict[str, np.ndarray] = {
        "Husky1": np.array([ 0.0,  0.0,  1.0, 0.0,
                            -1.0,  0.0,  0.0, 0.055,
                             0.0, -1.0,  0.0, 0.85,
                             0.0,  0.0,  0.0, 1.0]).reshape(4, 4),
        "Husky2": np.array([ 0.0,  0.0,  1.0, 0.0,
                            -1.0,  0.0,  0.0, 0.055,
                             0.0, -1.0,  0.0, 0.85,
                             0.0,  0.0,  0.0, 1.0]).reshape(4, 4),
        "Drone1": np.array([ 0.0,  0.17364817766693033, 0.984807753012208, 0.35,
                            -1.0,  0.0,  0.0, 0.055,
                             0.0, -0.984807753012208, 0.17364817766693033, -0.2,
                             0.0,  0.0,  0.0, 1.0]).reshape(4, 4),
        "Drone2": np.array([ 0.0,  0.17364817766693033, 0.984807753012208, 0.35,
                            -1.0,  0.0,  0.0, 0.055,
                             0.0, -0.984807753012208, 0.17364817766693033, -0.2,
                             0.0,  0.0,  0.0, 1.0]).reshape(4, 4),
    }

    @staticmethod
    def load_data(dataset_path: str, robot_names: list[str], use_lidar: bool, use_gt_odom: bool,
                  skip_images: bool = False, skip_odom: bool = False, skip_ground_truth: bool = False,
                  *, replicate_hercules: bool = False) -> tuple[dict[str, DataParams], dict[str, OdometryData]]:
        """Load the HERCULES dataset using robotdataprocess.

        Loads RGB images, depth images, odometry, and ground truth poses for each
        robot, sets their lookup tolerances, and packages them into DataParams.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../V2.4.F").
            robot_names: Robots to load data for.
            use_lidar: Whether to load LiDAR instead of depth imagery.
            use_gt_odom: Whether to load ground-truth odometry instead of estimated odometry.
            skip_images: Whether to skip loading RGB/depth (or LiDAR) imagery.
            skip_odom: Whether to skip loading odometry.
            skip_ground_truth: Whether to skip loading ground-truth poses.
            replicate_hercules: Whether to use the original ROMAN paper's hardcoded camera
                extrinsics instead of the ones derived from settings.json.

        Returns:
            robot_data: {robot_name: DataParams} for each robot.
            gt_pose_data: {robot_name: OdometryData} for each robot.
        """

        base_path: Path = Path(dataset_path) / "data"

        # Reject an unknown dataset version up front, even with no robots to load
        dataset_version: str = Path(dataset_path).name
        if dataset_version not in HerculesDataLoaderSLAM.CROP_TIMES:
            raise KeyError(dataset_version)

        robot_data: dict[str, DataParams] = {}
        gt_pose_data: dict[str, OdometryData] = {}
        for robot in robot_names:
            print(f"Loading data for {robot} from {base_path / robot}...")

            # Load the raw robotdataprocess streams, minus whatever is skipped (see load_sensor_streams)
            rgb, depth, lidar, odom = HerculesDataLoaderSLAM.load_sensor_streams(
                dataset_path, robot, use_lidar, use_gt_odom, skip_images=skip_images, skip_odom=skip_odom)

            # Camera model and extrinsics (see get_calibration)
            calibration: SensorCalibration = HerculesDataLoaderSLAM.get_calibration(
                dataset_path, robot, replicate_hercules)

            # Convert RGB to the encoding the mapper expects, then set the image lookup tolerances
            if rgb is not None:
                rgb.to_encoding(ImageData.ImageEncoding.BGR8)
                rgb.set_lookup_params(SequentialDataLookupParams(time_tol=0.025))
            if depth is not None:
                depth.set_lookup_params(SequentialDataLookupParams(time_tol=0.025))

            # Odometry poses interpolate (calibration.T_O_to_OPT post-multiplied onto them gives camera poses)
            if odom is not None:
                odom.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=10000.0))

            # Load ground truth (see get_gt_pose)
            if not skip_ground_truth:
                gt_pose_data[robot] = HerculesDataLoaderSLAM.get_gt_pose(dataset_path, robot)

            # Create DataParams
            robot_data[robot] = DataParams(
                _img_data=rgb,
                _depth_data=depth,
                _pose_data=odom,
                calibration=calibration,
                dt=1/6,
                _lidar_data=lidar,
            )

        return robot_data, gt_pose_data

    @staticmethod
    def load_sensor_streams(dataset_path: str, robot: str, use_lidar: bool, use_gt_odom: bool,
                            skip_images: bool = False, skip_odom: bool = False, replicate_hercules: bool = False
                            ) -> tuple[Optional[ImageDataOnDisk], Optional[ImageDataOnDisk],
                                       Optional[LiDARData], Optional[OdometryData]]:
        """Raw robotdataprocess sensor streams for one HERCULES robot, cropped to its crop times.

        Extracted from load_data (which calls this and then sets lookup tolerances) so callers
        that want the native streams -- e.g. a node replaying them onto ROS topics -- reuse the
        same loading, cropping and frame conventions rather than mirroring them. RGB is returned
        in its on-disk encoding; load_data applies to_encoding(BGR8) itself.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../V2.4.F").
            robot: Robot name (e.g. "Husky1").
            use_lidar: Whether to load LiDAR instead of depth imagery.
            use_gt_odom: Whether to load ground-truth odometry instead of estimated odometry.
            skip_images: Whether to skip loading RGB/depth (or LiDAR) imagery; rgb, depth and
                lidar are then None.
            skip_odom: Whether to skip loading odometry; odom is then None.
            replicate_hercules: Unused; taken so every loader function accepts DataLoaderSLAM.loader_kwargs.

        Returns:
            (rgb, depth, lidar, odom); with imagery loaded, exactly one of depth and lidar is None.
        """
        dataset_version: str = Path(dataset_path).name
        base_path: Path = Path(dataset_path) / "data"
        input_path: Path = base_path / robot
        start, end = HerculesDataLoaderSLAM.CROP_TIMES[dataset_version][robot]

        rgb: Optional[ImageDataOnDisk] = None
        depth: Optional[ImageDataOnDisk] = None
        lidar: Optional[LiDARData] = None
        if not skip_images:
            # Load RGB images (lazy, loaded from disk on access)
            rgb = ImageDataOnDisk.from_image_files(input_path / 'rgb_stereo_left', 'rgb')
            rgb.crop_data(start, end)

            # Load depth images (lazy, loaded from disk on access) or LiDAR
            if use_lidar:
                lidar = LiDARData.from_npy_files(input_path / 'lidar', 'lidar', CoordinateFrame.NED)
                lidar.crop_data(start, end)
                lidar.to_FLU_frame()
            else:
                depth = ImageDataOnDisk.from_npy_files(input_path / 'depth', 'depth')
                depth.crop_data(start, end)

        if skip_odom:
            return rgb, depth, lidar, None

        # Load odometry
        if use_gt_odom:
            odom: OdometryData = OdometryData.from_csv(
                input_path / "pose_world_frame.txt", f'{robot}/odom', f'{robot}/ground_truth/base_link',
                CoordinateFrame.NED, False)
            odom.to_coordinate_frame(CoordinateFrame.FLU)
        else:
            if dataset_version == "SmallTownSequence":
                odom = OdometryData.from_csv(base_path.parent / 'results' / 'LIO-SAM/' / robot / "odometryHighHertz.csv",
                                        "world", "robot", CoordinateFrame.NED, True, None)
                H_L_to_I_in_NED: np.ndarray = np.array([[1.0,  0.0,  0.0,  0.0],
                                                        [0.0,  1.0,  0.0,  0.0],
                                                        [0.0,  0.0,  1.0,  0.5],
                                                        [0.0,  0.0,  0.0,  1.0]])

                # LIO-SAM output is W->L. However, our GT is W->I. Thus, we need to convert it (W->I = W->L @ L->I)
                odom.apply_transformation_right_side(H_L_to_I_in_NED)

                # Convert frame from NED to FLU
                odom.to_coordinate_frame(CoordinateFrame.FLU)

            else:
                input_coordinate_frame: CoordinateFrame = CoordinateFrame.NED if "Husky" in robot else CoordinateFrame.FLU
                odom = OdometryData.from_tum(base_path.parent / 'results' / 'FAST-LIVO2' / robot / (dataset_version + ".txt"),
                    f'{robot}/odom', f'{robot}/ground_truth/base_link', input_coordinate_frame)

                # Ensure coordinate frame (and robot lcoal frame) are both FLU
                odom.to_coordinate_frame(CoordinateFrame.FLU)
                if "Drone" in robot:
                    # Drone are in FLU frame but the local coordinate frame is NED
                    # Thus, this sets local coordinate frame to FLU as well.
                    R_NED_TO_FLU: np.ndarray = np.array([[1,  0,  0],
                                            [0, -1,  0],
                                            [0,  0, -1]])
                    odom._ori_apply_rotation_right_side(R.from_matrix(R_NED_TO_FLU))

        odom.crop_data(start, end)
        return rgb, depth, lidar, odom

    @staticmethod
    def get_calibration(dataset_path: str, robot: str, replicate_hercules: bool = False) -> SensorCalibration:
        """
        Camera model and extrinsics for one HERCULES robot. The extrinsics are derived from the
        dataset's AirSim settings.json, or replaced by the paper-hardcoded constants when
        replicate_hercules; every robot shares the class's camera model.

        Args:
            dataset_path: Root directory for one dataset version (its data/settings.json is read).
            robot: Robot name (e.g. "Husky1").
            replicate_hercules: Whether to use the original ROMAN paper's hardcoded camera
                extrinsics instead of the ones derived from settings.json.
        Returns:
            SensorCalibration: The robot's calibration.
        """
        settings_json: str = str(Path(dataset_path) / "data" / 'settings.json')

        # Load and calculate T_O_TO_OPT
        H_R_to_C: TransformationData = TransformationData.from_HERCULES_settings_json(settings_json, robot, "camera", "stereo_left")
        H_C_to_O: TransformationData = TransformationData.optical_wrt_camera(CoordinateFrame.NED, "stereo_left", "stereo_left_optical")
        H_R_to_O: TransformationData = H_R_to_C.apply_transformation_right_side(H_C_to_O)
        H_R_to_O_in_FLU: TransformationData = H_R_to_O.to_coordinate_frame(CoordinateFrame.FLU, TransformType.ROTATION) # We want optical axes preserved

        # Calculate T_OPT_TO_FLU
        H_O_to_R_in_FLU: TransformationData = H_R_to_O_in_FLU.invert()

        # Load and calculate T_Base_LIDAR
        H_B_to_L: TransformationData = TransformationData.from_HERCULES_settings_json(settings_json, robot, "sensor", "LidarSensor1")
        H_B_to_L_in_FLU: TransformationData = H_B_to_L.to_coordinate_frame(CoordinateFrame.FLU, TransformType.CHANGE_OF_BASIS)

        T_O_to_OPT: np.ndarray = HerculesDataLoaderSLAM.T_O_TO_OPT[robot] if replicate_hercules else H_R_to_O_in_FLU.as_matrix()
        T_OPT_to_FLU: np.ndarray = (HerculesDataLoaderSLAM.T_OPT_TO_FLU[robot] if replicate_hercules
                                    else H_O_to_R_in_FLU.as_matrix())
        camera: CameraData = CameraData.from_K_mono('camera', HerculesDataLoaderSLAM.WIDTH, HerculesDataLoaderSLAM.HEIGHT,
                                                    HerculesDataLoaderSLAM.K, HerculesDataLoaderSLAM.D)
        return SensorCalibration(_camera=camera, T_OPT_to_FLU=T_OPT_to_FLU,
                                 T_O_to_OPT=T_O_to_OPT, T_base_lidar=H_B_to_L_in_FLU.as_matrix())

    @staticmethod
    def get_gt_pose(dataset_path: str, robot: str, replicate_hercules: bool = False) -> OdometryData:
        """
        Ground truth poses for one HERCULES robot, in the FLU frame and cropped.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../V2.4.F").
            robot: Robot name (e.g. "Husky1").
            replicate_hercules: Unused; taken so every loader function accepts DataLoaderSLAM.loader_kwargs.
        Returns:
            OdometryData: The robot's cropped ground-truth trajectory, with its lookup params set.
        """
        input_path: Path = Path(dataset_path) / "data" / robot
        start, end = HerculesDataLoaderSLAM.CROP_TIMES[Path(dataset_path).name][robot]

        ground_truth: OdometryData = OdometryData.from_csv(input_path / "pose_world_frame.txt", f'{robot}/odom',
                                                           f'{robot}/ground_truth/base_link', CoordinateFrame.NED, False)
        ground_truth.to_coordinate_frame(CoordinateFrame.FLU)
        ground_truth.crop_data(start, end)
        ground_truth.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=0.05))
        return ground_truth

    @staticmethod
    def get_path(dataset_ver: str, data_dir: Union[str, Path]) -> Path:
        """See DataLoaderSLAM.get_path."""
        return Path(data_dir) / "Hercules_datasets" / dataset_ver
