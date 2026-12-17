from __future__ import annotations

from .DataParams import DataParams
from pathlib import Path
from robotdataprocess import ImageDataOnDisk, LiDARData, OdometryData, PathData
from .SensorCalibration import SensorCalibration
from typing import Optional, Union


class DataLoaderSLAM:
    """Base class for per-dataset SLAM dataloaders.

    Subclasses (one per dataset, e.g. HerculesDataLoaderSLAM) implement `load_data`;
    `load_dataset` dispatches to the correct subclass by dataset name.
    """

    @staticmethod
    def load_dataset(dataset_name: str, dataset_ver: str, data_dir: Union[str, Path], robot_names: list[str],
                     use_lidar: bool, use_gt_odom: bool, skip_images: bool = False, skip_odom: bool = False,
                     skip_ground_truth: bool = False) -> tuple[dict[str, DataParams], dict[str, PathData]]:
        """Dispatch to the DataLoaderSLAM subclass for the named dataset, with each robot's ground truth moved onto
        the FLU frame its estimated poses describe (see SensorCalibration.ground_truth_in_flu).

        Args:
            dataset_name: One of "airmuseum", "hercules", "kimera_multi", "constellation".
            dataset_ver: Dataset version/sequence name, used to locate the dataset on disk.
            data_dir: The folder holding the dataset folders (e.g. ~/data), see get_path.
            robot_names: Robots to load data for.
            use_lidar: Whether to load LiDAR instead of depth imagery.
            use_gt_odom: Whether to load ground-truth odometry instead of estimated odometry.
            skip_images: Whether to skip loading RGB/depth (or LiDAR) imagery.
            skip_odom: Whether to skip loading odometry.
            skip_ground_truth: Whether to skip loading ground-truth poses.

        Returns:
            robot_data: {robot_name: DataParams} for each robot.
            gt_pose_data: {robot_name: PathData} for each robot, in its FLU frame.
        """
        loader: type[DataLoaderSLAM] = DataLoaderSLAM.loader_for(dataset_name)
        dataset_path: Path = loader.get_path(dataset_ver, data_dir)
        loaded: tuple[dict[str, DataParams], dict[str, PathData]] = loader.load_data(
            dataset_path, robot_names, use_lidar, use_gt_odom, skip_images, skip_odom, skip_ground_truth,
            **DataLoaderSLAM.loader_kwargs(dataset_name, dataset_ver))
        for robot, gt in loaded[1].items():
            loaded[0][robot].calibration.ground_truth_in_flu(gt)
        return loaded

    @staticmethod
    def load_ground_truth(dataset_name: str, dataset_ver: str, data_dir: Union[str, Path],
                          robot_names: list[str]) -> list[PathData]:
        """
        Only the robots' ground truth, exactly as load_dataset gives it (cropped and in each robot's FLU frame), for
        evaluating against.

        Args:
            dataset_name: One of "airmuseum", "hercules", "kimera_multi", "constellation".
            dataset_ver: Dataset version/sequence name.
            data_dir: The folder holding the dataset folders (e.g. ~/data), see get_path.
            robot_names: Robots to load ground truth for.
        Returns:
            list[PathData]: Each robot's ground truth, in robot_names order.
        """
        gt_pose_data: dict[str, PathData] = DataLoaderSLAM.load_dataset(
            dataset_name, dataset_ver, data_dir, robot_names, use_lidar=False, use_gt_odom=False, skip_images=True,
            skip_odom=True, skip_ground_truth=False)[1]
        return [gt_pose_data[robot] for robot in robot_names]

    @staticmethod
    def loader_kwargs(dataset_name: str, dataset_ver: str) -> dict:
        """
        The dataset-specific keyword arguments a family's loader functions take for one version, as
        load_dataset passes them; every other caller of a loader's functions passes these too.

        Args:
            dataset_name: One of "airmuseum", "hercules", "kimera_multi", "constellation".
            dataset_ver: Dataset version/sequence name.
        Returns:
            dict: ``replicate_hercules`` for HERCULES, ``sequence`` for Kimera-Multi, else nothing.
        """
        # Imported here (rather than at module scope) to avoid a circular import: each dataset
        # module imports DataLoaderSLAM from this module to subclass it.
        from .HerculesDataLoaderSLAM import HerculesDataLoaderSLAM
        from .KimeraMultiDataLoaderSLAM import KimeraMultiDataLoaderSLAM

        loader: type[DataLoaderSLAM] = DataLoaderSLAM.loader_for(dataset_name)
        if loader is HerculesDataLoaderSLAM:
            return {'replicate_hercules': dataset_ver != 'SmallTownSequence'}
        if loader is KimeraMultiDataLoaderSLAM:
            return {'sequence': dataset_ver}
        return {}

    @staticmethod
    def loader_for(dataset_name: str) -> type['DataLoaderSLAM']:
        """The DataLoaderSLAM subclass handling a dataset family.

        Exposed standalone (not just inlined into load_dataset) so callers that need only
        the class -- e.g. to resolve get_path() without loading anything -- don't repeat
        this mapping.

        Args:
            dataset_name: One of "airmuseum", "hercules", "kimera_multi", "constellation".

        Returns:
            The subclass for that family.
        """
        # Imported here (rather than at module scope) to avoid a circular import: each dataset
        # module imports DataLoaderSLAM from this module to subclass it.
        from .AirMuseumDataLoaderSLAM import AirMuseumDataLoaderSLAM
        from .ConstellationDataLoaderSLAM import ConstellationDataLoaderSLAM
        from .HerculesDataLoaderSLAM import HerculesDataLoaderSLAM
        from .KimeraMultiDataLoaderSLAM import KimeraMultiDataLoaderSLAM

        loaders: dict[str, type[DataLoaderSLAM]] = {
            "airmuseum": AirMuseumDataLoaderSLAM,
            "hercules": HerculesDataLoaderSLAM,
            "kimera_multi": KimeraMultiDataLoaderSLAM,
            "constellation": ConstellationDataLoaderSLAM,
        }
        if dataset_name not in loaders:
            raise NotImplementedError(f"{dataset_name} not currently supported!")
        return loaders[dataset_name]

    @staticmethod
    def load_data(dataset_path: str, robot_names: list[str], use_lidar: bool, use_gt_odom: bool, skip_images: bool = False,
                    skip_odom: bool = False, skip_ground_truth: bool = False,
                    **kwargs) -> tuple[dict[str, DataParams], dict[str, PathData]]:
        """Load per-robot data for this dataset. Must be implemented by subclasses.

        Args:
            dataset_path: Root directory of the dataset on disk.
            robot_names: Robots to load data for.
            use_lidar: Whether to load LiDAR instead of depth imagery.
            use_gt_odom: Whether to load ground-truth odometry instead of estimated odometry.
            skip_images: Whether to skip loading RGB/depth (or LiDAR) imagery.
            skip_odom: Whether to skip loading odometry.
            skip_ground_truth: Whether to skip loading ground-truth poses.
            **kwargs: Dataset-specific extra arguments (e.g. `sequence` for Kimera-Multi).

        Returns:
            robot_data: {robot_name: DataParams} for each robot.
            gt_pose_data: {robot_name: PathData} for each robot.
        """
        raise NotImplementedError("load_data must be called on a DataLoaderSLAM subclass (e.g. HerculesDataLoaderSLAM).")

    @staticmethod
    def get_path(dataset_ver: str, data_dir: Union[str, Path]) -> Path:
        """Where this dataset's data lives on disk, i.e. the path `load_data` is given. Must be implemented by subclasses.

        Exposed standalone (not just inlined into `load_dataset`) so callers that need the
        dataset directory without loading it -- e.g. to read calibration or ground truth
        alone -- don't have to repeat this dir-name mapping.

        Args:
            dataset_ver: Dataset version/sequence.
            data_dir: The folder holding the dataset folders (e.g. ~/data, or the drive they are on).

        Returns:
            The dataset path for this family/version.
        """
        raise NotImplementedError("get_path must be called on a DataLoaderSLAM subclass (e.g. HerculesDataLoaderSLAM).")

    @staticmethod
    def get_calibration(dataset_path: str, robot: str, **kwargs) -> SensorCalibration:
        """
        One robot's camera model(s) and extrinsics, reading no sensor streams. Must be implemented
        by subclasses.

        Args:
            dataset_path: Root directory of the dataset on disk.
            robot: Robot to read the calibration of.
            **kwargs: Dataset-specific extra arguments (e.g. `sequence` for Kimera-Multi).
        Returns:
            SensorCalibration: The robot's calibration.
        """
        raise NotImplementedError("get_calibration must be called on a DataLoaderSLAM subclass "
                                  "(e.g. HerculesDataLoaderSLAM).")

    @staticmethod
    def get_gt_pose(dataset_path: str, robot: str, **kwargs) -> PathData:
        """
        One robot's ground-truth trajectory, reading no sensor streams. Must be implemented by subclasses.

        Args:
            dataset_path: Root directory of the dataset on disk.
            robot: Robot to read the ground truth of.
            **kwargs: Dataset-specific extra arguments (e.g. `sequence` for Kimera-Multi).
        Returns:
            PathData: The robot's ground-truth trajectory, with its lookup params set.
        """
        raise NotImplementedError("get_gt_pose must be called on a DataLoaderSLAM subclass "
                                  "(e.g. HerculesDataLoaderSLAM).")

    @staticmethod
    def load_sensor_streams(dataset_path: str, robot: str, use_lidar: bool, use_gt_odom: bool,
                            skip_images: bool = False, skip_odom: bool = False, **kwargs) -> \
                            tuple[Optional[ImageDataOnDisk], Optional[ImageDataOnDisk],
                                  Optional[LiDARData], Optional[OdometryData]]:
        """
        One robot's raw robotdataprocess sensor streams, cropped, in the frames load_data uses but not
        yet given lookup tolerances. Must be implemented by subclasses.

        Args:
            dataset_path: Root directory of the dataset on disk.
            robot: Robot to load the streams of.
            use_lidar: Whether to load LiDAR instead of depth imagery.
            use_gt_odom: Whether to load ground-truth odometry instead of estimated odometry.
            skip_images: Whether to skip loading RGB/depth (or LiDAR) imagery; those streams are then None.
            skip_odom: Whether to skip loading odometry; odom is then None.
            **kwargs: Dataset-specific extra arguments (e.g. `sequence` for Kimera-Multi).
        Returns:
            tuple: (rgb, depth, lidar, odom); with imagery loaded, exactly one of depth and lidar is None.
        """
        raise NotImplementedError("load_sensor_streams must be called on a DataLoaderSLAM subclass "
                                  "(e.g. HerculesDataLoaderSLAM).")

