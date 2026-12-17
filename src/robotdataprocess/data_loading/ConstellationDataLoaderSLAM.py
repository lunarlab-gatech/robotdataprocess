from __future__ import annotations

from .DataLoaderSLAM import DataLoaderSLAM
from .DataParams import DataParams
from decimal import Decimal
import numpy as np
from pathlib import Path
import re
from robotdataprocess import CameraData, CoordinateFrame, ImageData, ImageDataOnDisk, OdometryData, PathData, SequentialDataLookupParams
from robotdataprocess.data_types.GNSSData import GNSSData
from robotdataprocess.ros.Ros2BagWrapper import Ros2BagWrapper
from robotdataprocess.utils.conversion_utils import dec_arr_to_float_arr
from robotdataprocess.utils.vicon_utils import read_vicon_capture_times
from scipy.spatial.transform import Rotation as R
from .SensorCalibration import SensorCalibration
from typing import Optional, Union


class ConstellationDataLoaderSLAM(DataLoaderSLAM):
    """
    Dataloader for the Constellation dataset: one ROS2 bag and one phone-recorded GPX track per robot, with
    the GPX track (in a shared ENU frame) as position-only ground truth, or from VICON_VERSIONS on a Vicon Tracker
    export per recording (full poses in the VICON frame). A version holding several recordings of one
    robot names each recording's folder <Robot>_Run<n> (e.g. Go2_Run1): each loads with its robot's topics,
    calibration and settings, while what belongs to one recording (crop times, GNSS files, offline odometry, and
    per-version overrides) is looked up by the folder's name, which for a single recording is the robot's own.

    Warning:
        This class and its functions have not been human verified yet.
    """

    # Robots in the dataset
    ROBOTS: tuple[str, ...] = ("Go2", "Thunderstrike")

    # A recording's folder: its robot, then optionally _Run<n> when the version has several of that robot
    RUN_FOLDER: str = r"(?P<robot>[^_]+)(_Run\d+)?"

    # Per version, robots whose track is a GnssLogger log (its chipset GPS fixes) instead of its GPX track, <robot>.gpx
    GNSS_LOG_FILE: dict[str, dict[str, str]] = {"V1.2": {"Go2": "go2_gnss_log_2026_12_03_12_06_47.txt"},
                                                "V1.3": {"Go2": "go2_gnss_log_2026_12_03_15_35_39.txt"}}

    # Per version, robots whose track is the PX4 GPS (px4_msgs/SensorGps on /{robot}/gps) in their bag, by the CSV in
    # results/robotdataprocess of rangefinder heights above the ground, extracted from their PX4 log by
    # robotdataprocess's extract_px4_height.py. PX4's GPS altitude wanders by tens of metres, so each fix's ellipsoid
    # height is rebuilt as the ground's at takeoff plus the antenna's above the ground.
    PX4_GPS_HEIGHT_FILE: dict[str, dict[str, str]] = {"V1.3": {"Thunderstrike": "Thunderstrike_height_above_ground.csv"}}

    # Ellipsoid height (m) of the ground at takeoff: the median of the Go2 phone's fixes within 10 m (249.0 m) minus
    # the phone's 18.5 in above the ground
    TAKEOFF_GROUND_ALT: dict[str, dict[str, float]] = {"V1.3": {"Thunderstrike": 248.53}}

    # Height (m) of the antenna above the rangefinder's zero: 1 ft above the ground at rest, where it reads 0.0998 m
    GPS_ABOVE_RANGE_ZERO: dict[str, dict[str, float]] = {"V1.3": {"Thunderstrike": 0.2050}}

    # Per version, robots whose sensor streams are cropped to these UTC times instead of their GNSS track's span:
    # V1.3 Thunderstrike from 15 s after takeoff, once its odometry's gravity estimate has settled, to landing
    CROP_TIMES: dict[str, dict[str, tuple[str, str]]] = {"V1.3": {"Thunderstrike": ("1796327906.3", "1796328177.0")}}

    # The ENU origin shared by every robot's ground truth is the median of this robot's first fixes, per version
    # where it differs; V1.2 has no Thunderstrike track yet
    GT_ORIGIN_ROBOT: str = "Thunderstrike"
    GT_ORIGIN_ROBOT_BY_VERSION: dict[str, str] = {"V1.2": "Go2"}
    GT_ORIGIN_NUM_FIXES: int = 10

    # Both fixes around a GT lookup must be this close (s); covers the longest GPX gap (16 s, V1.0 Go2.gpx) with margin
    GT_TIME_TOL: float = 20.0

    # Half of each robot's camera period (seconds): Go2 ~14.6 Hz, Thunderstrike ~5.9 Hz
    IMG_TIME_TOL: dict[str, float] = {"Go2": 0.05, "Thunderstrike": 0.1}

    # From this version on, bags are recorded by constellation-nexus, with each robot's own topic names
    NEXUS_FIRST_VERSION: tuple[int, int] = (1, 4)
    # Each robot's own topics in those bags, by stream; the drone's odometry is cuVSLAM's, levelled by odom_correction
    NEXUS_TOPICS: dict[str, dict[str, str]] = {
        "Go2": {"rgb": "/Go2/rgb", "depth": "/Go2/depth", "camera_info": "/Go2/camera_info",
                "odom": "/utlidar/robot_odom"},
        "Thunderstrike": {"rgb": "/camera0/color/image_raw", "depth": "/camera0/aligned_depth_to_color/image_raw",
                          "camera_info": "/camera0/color/camera_info", "odom": "/visual_slam/tracking/odometry_level"}}
    # Robots whose odometry is stamped by a clock of their own (the Go2's body), moved onto the recording computer's
    NEXUS_CLOCK_CORRECTED: tuple[str, ...] = ("Go2",)
    # Half of each robot's camera period in those bags (seconds): both cameras ~15 Hz
    NEXUS_IMG_TIME_TOL: dict[str, float] = {"Go2": 0.05, "Thunderstrike": 0.033}

    # Pose of the IMU in the camera optical frame: Go2 Kalibr (2026-11-10), Thunderstrike inverted D435i factory TF
    T_OPT_TO_IMU: dict[str, np.ndarray] = {
        "Go2": np.array([[-0.031351, -0.999300, -0.020418,  0.002295],
                         [-0.072943,  0.022661, -0.997078,  0.076418],
                         [ 0.996843, -0.029770, -0.073602, -0.406380],
                         [ 0.0,       0.0,       0.0,       1.0     ]], dtype=np.float64),
        "Thunderstrike": np.array([[ 0.000400, -0.999998, -0.001784, 0.014824],
                                   [-0.005058,  0.001782, -0.999986, 0.000094],
                                   [ 0.999987,  0.000409, -0.005057, 0.000190],
                                   [ 0.0,       0.0,       0.0,      1.0     ]], dtype=np.float64),
    }

    # Pose of the IMU in the odometry child frame: Go2's base_link <- imu offset from the URDF, Thunderstrike none
    T_O_TO_IMU: dict[str, np.ndarray] = {
        "Go2": np.array([[1.0, 0.0, 0.0, -0.02557],
                         [0.0, 1.0, 0.0,  0.0    ],
                         [0.0, 0.0, 1.0,  0.04232],
                         [0.0, 0.0, 0.0,  1.0    ]], dtype=np.float64),
        "Thunderstrike": np.eye(4, dtype=np.float64),
    }

    # Pitch-up (deg) about the odometry child's y-axis to the level FLU frame; Thunderstrike measured at hover
    FLU_PITCH_UP_DEG: dict[str, float] = {"Go2": 0.0, "Thunderstrike": 18.6}

    # Per version where it differs: V1.3 Thunderstrike's camera read 20.3 deg down at rest
    FLU_PITCH_UP_DEG_BY_VERSION: dict[str, dict[str, float]] = {"V1.3": {"Thunderstrike": 20.0}}

    # Go2 GPS antenna position in the camera optical frame: 14 in behind the camera (-z), 1 in along +y
    GO2_GPS_IN_OPT: np.ndarray = np.array([0.0, 1.0 * 0.0254, -14.0 * 0.0254], dtype=np.float64)

    # Per version where it differs: V1.3's antenna sits 1.5 in higher (-y), 0.5 in along -y
    GO2_GPS_IN_OPT_BY_VERSION: dict[str, np.ndarray] = {
        "V1.3": np.array([0.0, -0.5 * 0.0254, -14.0 * 0.0254], dtype=np.float64)}

    # Rough Thunderstrike GPS position from its IMU in the levelled FLU frame: 1 ft back, 3.5 ft down
    THUNDERSTRIKE_GPS_FROM_IMU: np.ndarray = np.array([-1.0 * 0.3048, 0.0, -3.5 * 0.3048], dtype=np.float64)

    # Per version, Thunderstrike's GPS position from its camera instead, in the levelled FLU frame: V1.3's Here3+ is
    # 0.2 m back and 0.18 m up
    THUNDERSTRIKE_GPS_FROM_CAMERA_BY_VERSION: dict[str, np.ndarray] = {
        "V1.3": np.array([-0.2, 0.0, 0.18], dtype=np.float64)}

    # Up in each odometry world frame (None if already z-up); Thunderstrike's is its trajectory's thinnest axis
    ODOM_WORLD_UP: dict[str, Optional[np.ndarray]] = {
        "Go2": None,
        "Thunderstrike": np.array([0.4864, 0.6402, 0.5946], dtype=np.float64),
    }

    # Per version where it differs: V1.3 Thunderstrike's odometry starts level but its gravity drifts about 18 deg in
    # the first 15 s of flight; this is PX4's in-flight up in its odometry world
    ODOM_WORLD_UP_BY_VERSION: dict[str, dict[str, np.ndarray]] = {
        "V1.3": {"Thunderstrike": np.array([0.3105, 0.0406, 0.9497], dtype=np.float64)}}

    # Per version, robots whose odometry is computed offline instead of read from the bag, by method: a TUM file of
    # colour optical frame poses in a z-up world. V1.1 Thunderstrike flew after dark, which broke its onboard VIO.
    RESULTS_ODOM_METHOD: dict[str, dict[str, str]] = {"V1.1": {"Thunderstrike": "DepthICP"}}

    # Versions whose ground truth is a Vicon Tracker export and .xcp per recording, named ...-<Robot>-Run<n>, in this
    # folder of data/
    VICON_VERSIONS: tuple[str, ...] = ("V1.7",)
    VICON_FOLDER: str = "Ground_Truth_VICON_Tracker"
    # The VICON PC's standard-time UTC offset (EST)
    VICON_UTC_OFFSET_H: int = -5
    # Both poses around a GT lookup must be this close (s); covers V1.7's longest tracking gap (0.93 s, Go2_Run0)
    VICON_GT_TIME_TOL: float = 1.0
    # Rough pose of each robot's VICON body in its odometry child frame: hand-eye (AX = XB) fits of its V1.7 odometry
    # to the VICON poses, averaged over both runs (which agree within 0.8 deg and 2.4 cm; height is weakly observed)
    T_O_TO_VICON: dict[str, np.ndarray] = {
        "Go2": np.array([[0.08203203413183052, -0.9965866612793616, -0.009261313959119926, -0.0215489793421904],
                         [0.9964325896579437, 0.08219707394746006, -0.019124207226438417, 0.010133525012461135],
                         [0.019820182737759325, -0.007659477431977737, 0.9997742208927529, 0.09016249170127921],
                         [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
        "Thunderstrike": np.array([[0.0011285427780090562, -0.940651224353981, -0.3393729519460169,
                                    -0.1298139149593679],
                                   [0.9995129787965659, 0.011644557478088402, -0.028951847926407176,
                                    -0.011941277257210708],
                                   [0.03118543904472912, -0.33917499672366, 0.9402062486439299, 0.008396655818677897],
                                   [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
    }

    @staticmethod
    def load_data(dataset_path: str, robot_names: list[str], use_lidar: bool, use_gt_odom: bool,
                  skip_images: bool = False, skip_odom: bool = False,
                  skip_ground_truth: bool = False) -> tuple[dict[str, DataParams], dict[str, PathData]]:
        """Load the Constellation dataset using robotdataprocess.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../Constellation_Dataset/V1.0").
            robot_names: Robots to load data for.
            use_lidar: Unsupported for this dataset; must be False.
            use_gt_odom: Unsupported for this dataset (GPX has no orientation); must be False.
            skip_images: Whether to skip loading RGB/depth imagery.
            skip_odom: Whether to skip loading odometry.
            skip_ground_truth: Whether to skip loading ground-truth poses.

        Returns:
            robot_data: {robot_name: DataParams} for each robot.
            gt_pose_data: {robot_name: PathData} for each robot.
        """
        robot_data: dict[str, DataParams] = {}
        gt_pose_data: dict[str, PathData] = {}
        for robot in robot_names:
            print(f"Loading data for {robot} from {ConstellationDataLoaderSLAM._bag_path(dataset_path, robot)}...")

            # Calibration (see get_calibration) and the raw streams (see load_sensor_streams)
            calibration: SensorCalibration = ConstellationDataLoaderSLAM.get_calibration(dataset_path, robot)
            rgb, depth, _, odom = ConstellationDataLoaderSLAM.load_sensor_streams(
                dataset_path, robot, use_lidar, use_gt_odom, skip_images=skip_images, skip_odom=skip_odom)

            # Convert RGB to the encoding the mapper expects, then set both lookup tolerances (depth is aligned to RGB)
            if rgb is not None:
                img_time_tol: float = (ConstellationDataLoaderSLAM.NEXUS_IMG_TIME_TOL
                                       if ConstellationDataLoaderSLAM._recorded_by_nexus(dataset_path)
                                       else ConstellationDataLoaderSLAM.IMG_TIME_TOL)[
                                           ConstellationDataLoaderSLAM._robot_type(robot)]
                rgb.to_encoding(ImageData.ImageEncoding.BGR8)
                rgb.set_lookup_params(SequentialDataLookupParams(time_tol=img_time_tol))
                depth.set_lookup_params(SequentialDataLookupParams(time_tol=img_time_tol))

            # Odometry poses interpolate (calibration.T_O_to_OPT post-multiplied onto them gives camera poses)
            if odom is not None:
                odom.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=10.0))

            # Convert ground truth (see get_gt_pose)
            if not skip_ground_truth:
                gt_pose_data[robot] = ConstellationDataLoaderSLAM.get_gt_pose(dataset_path, robot)

            # Create DataParams
            robot_data[robot] = DataParams(
                _img_data=rgb,
                _depth_data=depth,
                _pose_data=odom,
                calibration=calibration,
                dt=1/6,
                _lidar_data=None,
            )

        return robot_data, gt_pose_data

    @staticmethod
    def get_calibration(dataset_path: str, robot: str) -> SensorCalibration:
        """
        Camera model and extrinsics for one Constellation robot. The camera model is read from the RGB camera_info
        and also serves depth, which is aligned to colour; the extrinsics are composed from the class's measured
        constants.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../Constellation_Dataset/V1.0").
            robot: Robot or recording name (e.g. "Go2" or "Go2_Run1").
        Returns:
            SensorCalibration: The robot's calibration.
        """
        ConstellationDataLoaderSLAM._robot_type(robot)
        cam_info: CameraData = CameraData.from_ros2_bag(ConstellationDataLoaderSLAM._bag_path(dataset_path, robot),
                                                        ConstellationDataLoaderSLAM._topic(dataset_path, robot,
                                                                                           'camera_info'))

        # Odometry child frame -> optical through the IMU, then optical -> the level FLU frame (see _T_O_to_FLU)
        T_O_to_OPT: np.ndarray = ConstellationDataLoaderSLAM._T_O_to_OPT(robot)
        T_O_to_FLU: np.ndarray = ConstellationDataLoaderSLAM._T_O_to_FLU(dataset_path, robot, T_O_to_OPT)
        T_OPT_to_FLU: np.ndarray = np.linalg.inv(T_O_to_OPT) @ T_O_to_FLU

        # VICON ground truth poses the VICON body, so give its pose in the FLU frame; GNSS ground truth is the FLU frame
        T_FLU_to_GTF: Optional[np.ndarray] = None
        if ConstellationDataLoaderSLAM._has_vicon(dataset_path):
            T_FLU_to_GTF = (np.linalg.inv(T_O_to_FLU)
                            @ ConstellationDataLoaderSLAM.T_O_TO_VICON[ConstellationDataLoaderSLAM._robot_type(robot)])

        camera: CameraData = CameraData.from_K_mono('camera', cam_info.width, cam_info.height, cam_info.K, cam_info.D)
        return SensorCalibration(_camera=camera, T_OPT_to_FLU=T_OPT_to_FLU, T_O_to_OPT=T_O_to_OPT,
                                 T_FLU_to_GTF=T_FLU_to_GTF)

    @staticmethod
    def get_gt_pose(dataset_path: str, robot: str) -> PathData:
        """
        Ground truth for one Constellation robot. For VICON_VERSIONS it is the recording's Vicon Tracker poses of the
        robot's VICON body (whose pose in the FLU frame is get_calibration's T_FLU_to_GTF, from the rough T_O_TO_VICON)
        in the VICON frame shared by every robot (see PathData.from_vicon_tracker_csv), cropped to where its bag and
        the capture overlap. Its times are on the VICON PC's clock, which is assumed close enough to the robots' that
        no offset between them is corrected. V1.7's tracking glitches are left in: brief jumps of over 10 deg or 5 cm
        between frames (Go2_Run0 85, Go2_Run1 7 including a 174 deg flip at frame 14182, Thunderstrike_Run0 6,
        Thunderstrike_Run1 none) besides untracked frames, which are dropped.
        Otherwise it is the robot's GNSS track in the ENU frame shared by every robot, with identity orientations as
        GNSS records none.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../Constellation_Dataset/V1.0").
            robot: Robot or recording name (e.g. "Go2" or "Go2_Run1").
        Returns:
            PathData: The robot's ground-truth trajectory, with its lookup params set.
        """
        ConstellationDataLoaderSLAM._robot_type(robot)
        if ConstellationDataLoaderSLAM._has_vicon(dataset_path):
            # Assumes the VICON PC's clock matches the robots' closely enough to compare against their streams
            csv_path: Path = ConstellationDataLoaderSLAM._vicon_csv(dataset_path, robot)
            vicon_path: PathData = PathData.from_vicon_tracker_csv(
                csv_path, csv_path.with_suffix('.xcp'), 'vicon', CoordinateFrame.FLU,
                ConstellationDataLoaderSLAM.VICON_UTC_OFFSET_H)
            vicon_path.crop_data(*ConstellationDataLoaderSLAM._crop_times(dataset_path, robot))
            vicon_path.set_lookup_params(
                SequentialDataLookupParams(interp=True, time_tol=ConstellationDataLoaderSLAM.VICON_GT_TIME_TOL))
            return vicon_path
        if ConstellationDataLoaderSLAM._recorded_by_nexus(dataset_path):
            raise NotImplementedError(f"Constellation {Path(dataset_path).name} ground truth comes from VICON, which "
                                      "is not read yet; load with skip_ground_truth.")
        gnss_list, origin = ConstellationDataLoaderSLAM._load_gnss_and_origin(dataset_path, [robot])
        gt_path: PathData = gnss_list[0].to_PathData('enu', origin)
        gt_path.set_lookup_params(
            SequentialDataLookupParams(interp=True, time_tol=ConstellationDataLoaderSLAM.GT_TIME_TOL))
        return gt_path

    @staticmethod
    def load_sensor_streams(dataset_path: str, robot: str, use_lidar: bool, use_gt_odom: bool,
                            skip_images: bool = False, skip_odom: bool = False) -> \
                            tuple[Optional[ImageDataOnDisk], Optional[ImageDataOnDisk], None, Optional[OdometryData]]:
        """
        Raw robotdataprocess sensor streams for one Constellation robot, cropped to its ground truth's span (see
        _crop_times) so results match whether or not ground truth is loaded. Odometry is the bag's, rotated into a z-up
        world frame where it is not already one, or for robots in RESULTS_ODOM_METHOD the offline result in the odometry
        child frame.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../Constellation_Dataset/V1.0").
            robot: Robot or recording name (e.g. "Go2" or "Go2_Run1").
            use_lidar: Unsupported for this dataset; must be False.
            use_gt_odom: Unsupported for this dataset (GPX has no orientation); must be False.
            skip_images: Whether to skip loading RGB/depth; both are then None.
            skip_odom: Whether to skip loading odometry; odom is then None.
        Returns:
            tuple: (rgb, depth, None, odom), with RGB in its on-disk RGB8 encoding.
        """
        robot_type: str = ConstellationDataLoaderSLAM._robot_type(robot)
        if use_lidar:
            raise NotImplementedError("Dataloading for LiDAR modality not supported for Constellation Dataset!")
        if use_gt_odom:
            raise NotImplementedError("Constellation ground truth is GPX positions without orientation, so it cannot "
                                      "replace odometry!")
        bag_path: Path = ConstellationDataLoaderSLAM._bag_path(dataset_path, robot)
        # Versions recorded by constellation-nexus are not cropped, unless their ground truth is VICON's
        nexus: bool = ConstellationDataLoaderSLAM._recorded_by_nexus(dataset_path)
        crop: Optional[tuple[Decimal, Decimal]] = (
            None if nexus and not ConstellationDataLoaderSLAM._has_vicon(dataset_path)
            else ConstellationDataLoaderSLAM._crop_times(dataset_path, robot))

        # Load RGB and depth (lazy, read from the bag on access)
        rgb: Optional[ImageDataOnDisk] = None
        depth: Optional[ImageDataOnDisk] = None
        if not skip_images:
            rgb = ImageDataOnDisk.from_ros2_bag(bag_path, ConstellationDataLoaderSLAM._topic(dataset_path, robot, 'rgb'))
            assert rgb.encoding == ImageData.ImageEncoding.RGB8
            if crop is not None:
                rgb.crop_data(*crop)
            depth = ImageDataOnDisk.from_ros2_bag(bag_path,
                                                  ConstellationDataLoaderSLAM._topic(dataset_path, robot, 'depth'))
            assert depth.encoding == ImageData.ImageEncoding._16UC1
            if crop is not None:
                depth.crop_data(*crop)

        # Load odometry: offline results moved from the optical to the odometry child frame, or the bag's odometry
        # with its world frame rotated to be z-up where needed
        odom: Optional[OdometryData] = None
        if not skip_odom:
            version: str = Path(dataset_path).name
            method: Optional[str] = ConstellationDataLoaderSLAM.RESULTS_ODOM_METHOD.get(version, {}).get(robot)
            if method is not None:
                odom = OdometryData.from_tum(Path(dataset_path) / 'results' / method / robot / f'{version}.txt',
                                             f'{robot}/odom', f'{robot}/{method}', CoordinateFrame.FLU)
                odom.apply_transformation_right_side(np.linalg.inv(ConstellationDataLoaderSLAM._T_O_to_OPT(robot)))
            else:
                odom = OdometryData.from_ros2_bag(
                    bag_path, ConstellationDataLoaderSLAM._topic(dataset_path, robot, 'odom'), CoordinateFrame.FLU,
                    correct_clock=nexus and robot_type in ConstellationDataLoaderSLAM.NEXUS_CLOCK_CORRECTED)
                T_GW_to_W: Optional[np.ndarray] = ConstellationDataLoaderSLAM._T_GW_to_W(dataset_path, robot)
                if T_GW_to_W is not None:
                    odom.apply_transformation_left_side(T_GW_to_W)
            if crop is not None:
                odom.crop_data(*crop)
        return rgb, depth, None, odom

    @staticmethod
    def get_path(dataset_ver: str, data_dir: Union[str, Path]) -> Path:
        """See DataLoaderSLAM.get_path."""
        return Path(data_dir) / "Constellation_Dataset" / dataset_ver

    @staticmethod
    def _robot_type(robot: str) -> str:
        """
        The robot a recording's folder name is of.

        Args:
            robot: A robot's name, or one followed by _Run<n> (e.g. "Go2_Run1").
        Returns:
            str: The robot's name (e.g. "Go2").
        Raises:
            ValueError: If robot is neither.
        """
        found: Optional[re.Match] = re.fullmatch(ConstellationDataLoaderSLAM.RUN_FOLDER, robot)
        if found is None or found.group('robot') not in ConstellationDataLoaderSLAM.ROBOTS:
            raise ValueError(f"Unknown Constellation robot {robot!r}; expected one of "
                             f"{ConstellationDataLoaderSLAM.ROBOTS}, or one followed by _Run<n>.")
        return found.group('robot')

    @staticmethod
    def _recorded_by_nexus(dataset_path: str) -> bool:
        """Whether a dataset version (its folder's name, e.g. "V1.4") is NEXUS_FIRST_VERSION or later."""
        found: Optional[re.Match] = re.fullmatch(r"V(\d+)\.(\d+)", Path(dataset_path).name)
        return (found is not None and
                (int(found.group(1)), int(found.group(2))) >= ConstellationDataLoaderSLAM.NEXUS_FIRST_VERSION)

    @staticmethod
    def _topic(dataset_path: str, robot: str, stream: str) -> str:
        """One recording's topic for a stream ("rgb", "depth", "camera_info" or "odom"), as its robot records it."""
        robot_type: str = ConstellationDataLoaderSLAM._robot_type(robot)
        if ConstellationDataLoaderSLAM._recorded_by_nexus(dataset_path):
            return ConstellationDataLoaderSLAM.NEXUS_TOPICS[robot_type][stream]
        return f'/{robot_type}/{stream}'

    @staticmethod
    def _has_vicon(dataset_path: str) -> bool:
        """Whether a dataset version's ground truth is Vicon Tracker's (see VICON_VERSIONS)."""
        return Path(dataset_path).name in ConstellationDataLoaderSLAM.VICON_VERSIONS

    @staticmethod
    def _vicon_csv(dataset_path: str, robot: str) -> Path:
        """
        One recording's Vicon Tracker export: the file in VICON_FOLDER named for it with dashes (e.g. Go2_Run1's ends
        in -Go2-Run1.csv); its .xcp has the same name.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../Constellation_Dataset/V1.7").
            robot: Robot or recording name (e.g. "Go2_Run1").
        Returns:
            Path: The export's path.
        Raises:
            ValueError: If there is not exactly one such file.
        """
        suffix: str = '-' + robot.replace('_', '-') + '.csv'
        folder: Path = Path(dataset_path) / 'data' / ConstellationDataLoaderSLAM.VICON_FOLDER
        found: list[Path] = sorted(p for p in folder.iterdir() if p.name.endswith(suffix))
        if len(found) != 1:
            raise ValueError(f"Expected one Vicon Tracker export ending in {suffix} in {folder}, found {found}.")
        return found[0]

    @staticmethod
    def _bag_path(dataset_path: str, robot: str) -> Path:
        """The directory of one robot's ROS2 bag."""
        return Path(dataset_path) / 'data' / robot

    @staticmethod
    def _load_gnss(dataset_path: str, robot: str) -> GNSSData:
        """
        One robot's GNSS track: for versions in PX4_GPS_HEIGHT_FILE its bag's PX4 GPS fixes with ellipsoid heights
        rebuilt from its rangefinder (held at the first or last reading outside the CSV's span, when it is on the
        ground), for versions in GNSS_LOG_FILE the chipset GPS fixes of its GnssLogger log (WGS-84 ellipsoid
        altitudes), otherwise its GPX track with altitudes assumed above the EGM2008 geoid (iOS reports altitude above
        sea level).

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../Constellation_Dataset/V1.0").
            robot: Robot or recording name (e.g. "Go2" or "Go2_Run1").
        Returns:
            GNSSData: The track's fixes.
        """
        version: str = Path(dataset_path).name
        data_path: Path = Path(dataset_path) / 'data'
        height_file: Optional[str] = ConstellationDataLoaderSLAM.PX4_GPS_HEIGHT_FILE.get(version, {}).get(robot)
        if height_file is not None:
            # The GPS's own altitudes are discarded, so their reference does not matter
            gps: GNSSData = GNSSData.from_ros2_bag(ConstellationDataLoaderSLAM._bag_path(dataset_path, robot),
                                                   f'/{robot}/gps', robot, data_path / 'msgs',
                                                   GNSSData.AltitudeReference.UNKNOWN)
            heights: np.ndarray = np.loadtxt(Path(dataset_path) / 'results' / 'robotdataprocess' / height_file,
                                             delimiter=',', skiprows=1)
            above_range_zero: np.ndarray = np.interp(dec_arr_to_float_arr(gps.timestamps), heights[:, 0],
                                                     heights[:, 1])
            altitudes: np.ndarray = (ConstellationDataLoaderSLAM.TAKEOFF_GROUND_ALT[version][robot]
                                     + ConstellationDataLoaderSLAM.GPS_ABOVE_RANGE_ZERO[version][robot]
                                     + above_range_zero)
            lat_lon_alt: np.ndarray = gps.lat_lon_alt.copy()
            lat_lon_alt[:, 2] = [Decimal(str(alt)) for alt in altitudes]
            return GNSSData(robot, gps.timestamps, lat_lon_alt, GNSSData.AltitudeReference.ELLIPSOID, gps.fix,
                            gps.sat)
        log_file: Optional[str] = ConstellationDataLoaderSLAM.GNSS_LOG_FILE.get(version, {}).get(robot)
        if log_file is not None:
            return GNSSData.from_gnsslogger_txt(data_path / log_file, robot, 'GPS')
        return GNSSData.from_gpx(Path(dataset_path) / 'data' / f'{robot}.gpx', robot,
                                 GNSSData.AltitudeReference.GEOID_EGM2008)

    @staticmethod
    def _load_gnss_and_origin(dataset_path: str, robots: list[str]) -> tuple[list[GNSSData], np.ndarray]:
        """
        GNSS tracks of the given robots (see _load_gnss), and the latitude, longitude and altitude of the ENU frame
        every robot's ground truth shares: the median of the origin robot's first fixes, as the very first fix can be
        a startup outlier. Each track is loaded once, the origin robot's too, whether or not it is in robots.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../Constellation_Dataset/V1.0").
            robots: Robot names (e.g. ["Go2"]).
        Returns:
            tuple: (tracks in robots order, (3,) origin latitude (deg), longitude (deg) and altitude (m)).
        """
        origin_robot: str = ConstellationDataLoaderSLAM.GT_ORIGIN_ROBOT_BY_VERSION.get(
            Path(dataset_path).name, ConstellationDataLoaderSLAM.GT_ORIGIN_ROBOT)
        gnss_by_robot: dict[str, GNSSData] = {r: ConstellationDataLoaderSLAM._load_gnss(dataset_path, r)
                                              for r in dict.fromkeys(robots + [origin_robot])}
        first_fixes: np.ndarray = dec_arr_to_float_arr(
            gnss_by_robot[origin_robot].lat_lon_alt[:ConstellationDataLoaderSLAM.GT_ORIGIN_NUM_FIXES])
        return [gnss_by_robot[r] for r in robots], np.median(first_fixes, axis=0)

    @staticmethod
    def _crop_times(dataset_path: str, robot: str) -> tuple[Decimal, Decimal]:
        """
        The span to crop one robot's sensor streams to: for VICON_VERSIONS where its bag and the VICON capture
        overlap, otherwise its CROP_TIMES for the version, otherwise its GNSS track's span, outside of which its
        ground truth cannot be queried.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../Constellation_Dataset/V1.0").
            robot: Robot or recording name (e.g. "Go2" or "Go2_Run1").
        Returns:
            tuple: (start, end) absolute timestamps in seconds.
        Raises:
            ValueError: If the bag and the VICON capture do not overlap.
        """
        if ConstellationDataLoaderSLAM._has_vicon(dataset_path):
            bag_start, bag_end = Ros2BagWrapper(ConstellationDataLoaderSLAM._bag_path(dataset_path, robot),
                                                None).get_time_span()
            capture_start, capture_end = read_vicon_capture_times(
                ConstellationDataLoaderSLAM._vicon_csv(dataset_path, robot).with_suffix('.xcp'),
                ConstellationDataLoaderSLAM.VICON_UTC_OFFSET_H)
            start, end = max(bag_start, capture_start), min(bag_end, capture_end)
            if start >= end:
                raise ValueError(f"{robot}'s bag ({bag_start}-{bag_end} s) and VICON capture ({capture_start}-"
                                 f"{capture_end} s) do not overlap.")
            return start, end
        crop: Optional[tuple[str, str]] = ConstellationDataLoaderSLAM.CROP_TIMES.get(
            Path(dataset_path).name, {}).get(robot)
        if crop is not None:
            return Decimal(crop[0]), Decimal(crop[1])
        gnss: GNSSData = ConstellationDataLoaderSLAM._load_gnss(dataset_path, robot)
        return Decimal(gnss.timestamps[0]), Decimal(gnss.timestamps[-1])

    @staticmethod
    def _T_O_to_OPT(robot: str) -> np.ndarray:
        """
        Pose of the colour optical frame in the odometry child frame, composed through the IMU.

        Args:
            robot: Robot or recording name (e.g. "Go2" or "Go2_Run1").
        Returns:
            np.ndarray: 4x4 pose of the optical frame in the odometry child frame.
        """
        robot_type: str = ConstellationDataLoaderSLAM._robot_type(robot)
        return (ConstellationDataLoaderSLAM.T_O_TO_IMU[robot_type]
                @ np.linalg.inv(ConstellationDataLoaderSLAM.T_OPT_TO_IMU[robot_type]))

    @staticmethod
    def _T_O_to_FLU(dataset_path: str, robot: str, T_O_to_OPT: np.ndarray) -> np.ndarray:
        """
        Pose of the FLU frame in the odometry child frame (O, as in T_O_to_OPT): level FLU axes from the version's
        pitch, placed at the camera for VICON_VERSIONS, otherwise at the robot's GPS antenna (its GNSS ground truth).

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../Constellation_Dataset/V1.0").
            robot: Robot or recording name (e.g. "Go2" or "Go2_Run1").
            T_O_to_OPT: Pose of the camera optical frame in the odometry child frame.
        Returns:
            np.ndarray: 4x4 pose of the FLU frame in the odometry child frame.
        """
        version: str = Path(dataset_path).name
        robot_type: str = ConstellationDataLoaderSLAM._robot_type(robot)
        pitch_up_deg: float = ConstellationDataLoaderSLAM.FLU_PITCH_UP_DEG_BY_VERSION.get(version, {}).get(
            robot, ConstellationDataLoaderSLAM.FLU_PITCH_UP_DEG[robot_type])
        R_O_to_FLU: np.ndarray = R.from_euler('y', -pitch_up_deg, degrees=True).as_matrix()
        T_O_to_FLU: np.ndarray = np.eye(4)
        T_O_to_FLU[:3, :3] = R_O_to_FLU

        # At the camera with VICON; else Go2's antenna is measured in its camera's optical frame, and Thunderstrike's
        # along the level axes, from its camera where the version lists it, otherwise from its IMU
        gps_from_camera: Optional[np.ndarray] = (
            ConstellationDataLoaderSLAM.THUNDERSTRIKE_GPS_FROM_CAMERA_BY_VERSION.get(version))
        if ConstellationDataLoaderSLAM._has_vicon(dataset_path):
            T_O_to_FLU[:3, 3] = T_O_to_OPT[:3, 3]
        elif robot_type == "Go2":
            gps_in_opt: np.ndarray = ConstellationDataLoaderSLAM.GO2_GPS_IN_OPT_BY_VERSION.get(
                version, ConstellationDataLoaderSLAM.GO2_GPS_IN_OPT)
            T_O_to_FLU[:3, 3] = (T_O_to_OPT @ np.append(gps_in_opt, 1.0))[:3]
        elif gps_from_camera is not None:
            T_O_to_FLU[:3, 3] = T_O_to_OPT[:3, 3] + R_O_to_FLU @ gps_from_camera
        else:
            T_O_to_FLU[:3, 3] = (ConstellationDataLoaderSLAM.T_O_TO_IMU[robot_type][:3, 3]
                                 + R_O_to_FLU @ ConstellationDataLoaderSLAM.THUNDERSTRIKE_GPS_FROM_IMU)
        return T_O_to_FLU

    @staticmethod
    def _T_GW_to_W(dataset_path: str, robot: str) -> Optional[np.ndarray]:
        """
        Pose of one robot's odometry world frame in a gravity-aligned world frame: the smallest rotation taking the
        version's odometry world up onto +z, leaving yaw arbitrary.

        Args:
            dataset_path: Root directory for one dataset version (e.g. ".../Constellation_Dataset/V1.0").
            robot: Robot name (e.g. "Thunderstrike").
        Returns:
            np.ndarray | None: 4x4 rotation, or None when the odometry world frame is already z-up.
        """
        # cuVSLAM's odometry in versions recorded by constellation-nexus is levelled already, by odom_correction
        if ConstellationDataLoaderSLAM._recorded_by_nexus(dataset_path):
            return None
        up: Optional[np.ndarray] = ConstellationDataLoaderSLAM.ODOM_WORLD_UP_BY_VERSION.get(
            Path(dataset_path).name, {}).get(robot, ConstellationDataLoaderSLAM.ODOM_WORLD_UP[
                ConstellationDataLoaderSLAM._robot_type(robot)])
        if up is None:
            return None

        # Rotate about up x z by the angle between them
        up = up / np.linalg.norm(up)
        axis: np.ndarray = np.cross(up, np.array([0.0, 0.0, 1.0]))
        angle: float = float(np.arctan2(np.linalg.norm(axis), up[2]))
        T_GW_to_W: np.ndarray = np.eye(4)
        T_GW_to_W[:3, :3] = R.from_rotvec(axis / np.linalg.norm(axis) * angle).as_matrix()
        return T_GW_to_W
