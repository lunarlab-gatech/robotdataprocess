from pathlib import Path
from robotdataprocess import PathData
from robotdataprocess.data_loading.DataLoaderSLAM import DataLoaderSLAM
from typing import Dict, List, Union


class GroundTruthLoader:
    """
    SLAMEvaluator's load_gt_data_fn: loads a sequence's ground truth through its dataset's loader (see
    DataLoaderSLAM.load_ground_truth). A class rather than a closure so run_evaluation's multiprocessing pool can pickle
    it.

    Attributes:
        dataset_name_by_seq: The dataset name (e.g. "airmuseum") of every sequence that may be evaluated.
        data_dir: The folder holding the dataset folders (e.g. ~/data).
    """

    dataset_name_by_seq: Dict[str, str]
    data_dir: Union[str, Path]

    def __init__(self, dataset_name_by_seq: Dict[str, str], data_dir: Union[str, Path]):
        self.dataset_name_by_seq: Dict[str, str] = dataset_name_by_seq
        self.data_dir: Union[str, Path] = data_dir

    def __call__(self, dataset_seq: str, robot_names: List[str]) -> List[PathData]:
        """
        One sequence's ground truth.

        Args:
            dataset_seq: The sequence (dataset version), e.g. "Scenario3".
            robot_names: Robots to load ground truth for.
        Returns:
            List[PathData]: Each robot's ground truth, in robot_names order.
        """
        return DataLoaderSLAM.load_ground_truth(self.dataset_name_by_seq[dataset_seq], dataset_seq, self.data_dir,
                                                robot_names)
