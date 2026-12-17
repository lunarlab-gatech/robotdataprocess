from __future__ import annotations

from .DataLoaderSLAM import DataLoaderSLAM
from .DataParams import DataParams
import numpy as np
from pathlib import Path
import re
from robotdataprocess import CameraData, CoordinateFrame, ImageData, ImageDataOnDisk, OdometryData, SequentialDataLookupParams
from .SensorCalibration import SensorCalibration
from typing import Optional, Union


class KimeraMultiDataLoaderSLAM(DataLoaderSLAM):
    """Dataloader for the Kimera-Multi dataset."""

    # Pose of the FLU frame (which its ground truth poses) in the camera optical frame, shared by every robot.
    T_OPT_TO_FLU: np.ndarray = np.array([[0, -1,  0, 0],
                                         [0,  0, -1, 0],
                                         [1,  0,  0, 0],
                                         [0,  0,  0, 1]], dtype=np.float64)

    @staticmethod
    def load_data(dataset_path: str, robot_names: list[str], use_lidar: bool, use_gt_odom: bool,
                  skip_images: bool = False, skip_odom: bool = False, skip_ground_truth: bool = False,
                  *, sequence: str) -> tuple[dict[str, DataParams], dict[str, OdometryData]]:
        """Load the Kimera-Multi dataset using robotdataprocess.

        Args:
            dataset_path: Root directory containing the per-sequence ROS1 bags.
            robot_names: Robots to load data for.
            use_lidar: Unsupported for this dataset; must be False.
            use_gt_odom: Whether to load ground-truth odometry instead of Kimera-VIO-ROS odometry.
            skip_images: Whether to skip loading RGB/depth imagery.
            skip_odom: Whether to skip loading odometry.
            skip_ground_truth: Whether to skip loading ground-truth poses.
            sequence: Sequence name (e.g. "campus_tunnels_1207_compressed").

        Returns:
            robot_data: {robot_name: DataParams} for each robot.
            gt_pose_data: {robot_name: OdometryData} for each robot.
        """

        if use_lidar:
            raise NotImplementedError(f"Dataloading for LiDAR modality not currently supported for Kimera-Multi Dataset!")

        robot_data: dict[str, DataParams] = {}
        gt_pose_data: dict[str, OdometryData] = {}
        for robot in robot_names:
            print(f"Loading data for {robot} from {KimeraMultiDataLoaderSLAM._sequence_paths(dataset_path, robot, sequence)[0]}...")

            # Calibration (see get_calibration) and the raw streams (see load_sensor_streams)
            calibration: SensorCalibration = KimeraMultiDataLoaderSLAM.get_calibration(dataset_path, robot,
                                                                                      sequence=sequence)
            rgb, depth, _, odom = KimeraMultiDataLoaderSLAM.load_sensor_streams(
                dataset_path, robot, use_lidar, use_gt_odom, skip_images=skip_images, skip_odom=skip_odom,
                sequence=sequence)

            # Set each stream's lookup tolerance (the odometry poses are camera poses, so nothing is post-multiplied)
            if rgb is not None:
                rgb.set_lookup_params(SequentialDataLookupParams(time_tol=0.083333333))
                depth.set_lookup_params(SequentialDataLookupParams(time_tol=0.083333333))
            if odom is not None:
                odom.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=10.0))

            if not skip_ground_truth:
                gt_pose_data[robot] = KimeraMultiDataLoaderSLAM.get_gt_pose(dataset_path, robot, sequence=sequence)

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
    def get_calibration(dataset_path: str, robot: str, *, sequence: str) -> SensorCalibration:
        """
        Camera models and extrinsic for one Kimera-Multi robot, from its RGB and depth camera_info. The two
        cameras have separate intrinsics but must share an image size.

        Args:
            dataset_path: Root directory containing the per-sequence ROS1 bags.
            robot: Robot name (e.g. "acl_jackal").
            sequence: Sequence name (e.g. "campus_tunnels_1207_compressed").
        Returns:
            SensorCalibration: The robot's calibration; its odometry is not post-multiplied.
        """
        input_path, _, _ = KimeraMultiDataLoaderSLAM._sequence_paths(dataset_path, robot, sequence)
        rgb_inf: CameraData = CameraData.from_ros1_bag(input_path, f'/{robot}/forward/color/camera_info')
        depth_inf: CameraData = CameraData.from_ros1_bag(input_path, f'/{robot}/forward/depth/camera_info')
        assert rgb_inf.width == depth_inf.width
        assert rgb_inf.height == depth_inf.height

        # NOTE: According to camera_info, RGB is distorted and depth is not; additionally it seems
        # likely based on origin sensor (D455) and topic names that depth is rectified to the stereo
        # cameras but rgb is not. Finally, seems likely color and depth are not aligned.

        # However, the dataset does not seem to contain the necessary extrinsic information for
        # color to depth alignment or rectification. Addtionally, the original experimental
        # code for the ROMAN paper also just loads these images directly. Thus, it appears that
        # it was assumed that these differences were neglibible. Since we lack the information
        # to correct these differences, we will replicate their experimental protocol and follow
        # their convention for dataloading.
        return SensorCalibration(
            _camera=CameraData.from_K_mono('camera', rgb_inf.width, rgb_inf.height, rgb_inf.K, rgb_inf.D),
            T_OPT_to_FLU=KimeraMultiDataLoaderSLAM.T_OPT_TO_FLU,
            _depth_camera=CameraData.from_K_mono('camera', depth_inf.width, depth_inf.height, depth_inf.K, depth_inf.D))

    @staticmethod
    def get_gt_pose(dataset_path: str, robot: str, *, sequence: str) -> OdometryData:
        """
        Ground truth poses for one Kimera-Multi robot.

        NOTE: I couldn't find official confirmation that FLU frame is same frame that
        GT is is, but ROMAN code compares FLU predicted to GT for evaluation, and I visually
        verified that they could be the same frame, so we'll just follow their convention.

        Args:
            dataset_path: Root directory containing the per-sequence ROS1 bags.
            robot: Robot name (e.g. "acl_jackal").
            sequence: Sequence name (e.g. "campus_tunnels_1207_compressed").
        Returns:
            OdometryData: The robot's ground-truth trajectory, with its lookup params set.
        """
        _, _, gt_csv = KimeraMultiDataLoaderSLAM._sequence_paths(dataset_path, robot, sequence)
        ground_truth: OdometryData = OdometryData.from_csv(gt_csv, 'world', 'robot', CoordinateFrame.FLU, True, None,
                                                           ts_in_ns=True)
        ground_truth.set_lookup_params(SequentialDataLookupParams(interp=True, time_tol=10.0))
        return ground_truth

    @staticmethod
    def load_sensor_streams(dataset_path: str, robot: str, use_lidar: bool, use_gt_odom: bool,
                            skip_images: bool = False, skip_odom: bool = False, *, sequence: str) -> \
                            tuple[Optional[ImageDataOnDisk], Optional[ImageDataOnDisk], None, Optional[OdometryData]]:
        """
        Raw robotdataprocess sensor streams for one Kimera-Multi robot: RGB, depth and Kimera-VIO odometry.

        Args:
            dataset_path: Root directory containing the per-sequence ROS1 bags.
            robot: Robot name (e.g. "acl_jackal").
            use_lidar: Unsupported for this dataset; must be False.
            use_gt_odom: Unsupported: the ground truth's local frame (FLU) is not the RDF odometry expects.
            skip_images: Whether to skip loading RGB/depth; both are then None.
            skip_odom: Whether to skip loading odometry; odom is then None.
            sequence: Sequence name (e.g. "campus_tunnels_1207_compressed").
        Returns:
            tuple: (rgb, depth, None, odom).
        """
        if use_lidar:
            raise NotImplementedError(f"Dataloading for LiDAR modality not currently supported for Kimera-Multi Dataset!")
        input_path, odom_path, gt_csv = KimeraMultiDataLoaderSLAM._sequence_paths(dataset_path, robot, sequence)

        rgb: Optional[ImageDataOnDisk] = None
        depth: Optional[ImageDataOnDisk] = None
        if not skip_images:
            rgb = ImageDataOnDisk.from_ros1_bag(input_path, f'/{robot}/forward/color/image_raw/compressed')
            assert rgb.encoding == ImageData.ImageEncoding.BGR8
            depth = ImageDataOnDisk.from_ros1_bag(input_path, f'/{robot}/forward/depth/image_rect_raw')
            assert depth.encoding == ImageData.ImageEncoding._16UC1

        # Load odometry from Kimera-VIO-ROS
        odom: Optional[OdometryData] = None
        if not skip_odom:
            if use_gt_odom:
                odom = OdometryData.from_csv(gt_csv, 'world', 'robot', CoordinateFrame.FLU, True, None, ts_in_ns=True)
                raise NotImplementedError("This dataloader expects odometry data to have a local coordinate frame of RDF, " \
                                        "but GT Odom has local coordiante frame of FLU")
            # Coordinate Frame is None because frame is FLU but local coordinate frame is RDF; this gets corrected
            # into full FLU when T_OPT_to_FLU is applied in the pipeline later
            odom = OdometryData.from_ros1_bag(odom_path, f'/{robot}/kimera_vio_ros/odometry', CoordinateFrame.NONE)
        return rgb, depth, None, odom

    @staticmethod
    def _sequence_paths(dataset_path: str, robot: str, sequence: str) -> tuple[Path, Path, Path]:
        """
        Where one robot's data lives for a sequence.

        Args:
            dataset_path: Root directory containing the per-sequence ROS1 bags.
            robot: Robot name (e.g. "acl_jackal").
            sequence: Sequence name, whose 4-digit number names its files (e.g. "campus_tunnels_1207_compressed").
        Returns:
            tuple: (sensor bag, Kimera-VIO odometry bag, ground-truth csv).
        """
        # Extract sequence number (e.g. "campus_tunnels_1207_compressed" -> "12_07_")
        seq_num: str = re.search(r'\d{4}', sequence).group()
        seq_prefix: str = f"{seq_num[:2]}_{seq_num[2:]}_"
        base_path: Path = Path(dataset_path) / sequence
        return (base_path / (seq_prefix + robot + ".bag"), base_path / 'Kimera-VIO-Odom' / (robot + ".bag"),
                Path(dataset_path) / "ground_truth" / seq_num / (robot + "_gt_odom.csv"))

    @staticmethod
    def get_path(dataset_ver: str, data_dir: Union[str, Path]) -> Path:
        """See DataLoaderSLAM.get_path."""
        return Path(data_dir) / "Kimera-Multi_Dataset" / 'data'
