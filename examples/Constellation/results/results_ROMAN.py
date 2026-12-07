import getpass
import numpy as np
import sys
from pathlib import Path
from robotdataprocess import OdometryData
from robotdataprocess.data_types.GNSSData import GNSSData
from robotdataprocess.eval.RobotGroup import RobotGroupViz
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path('/home') / getpass.getuser() / 'Research' / 'ROMAN_DEVEL'))
from MeronomyGraph.data_loading.constellation import ConstellationDataLoaderSLAM

def load_gnss_ROMAN(dataset_seq: str, robot_names: List[str]) -> Tuple[List[GNSSData], np.ndarray]:
    """
    Loads a set of robots' GNSS tracks and the ENU origin they share, both as MeronomyGraph's Constellation dataloader
    reads them, so each version's track source and ENU origin match its results.

    Args:
        dataset_seq (str): The dataset version, e.g. "V1.3".
        robot_names (List[str]): Robot names, e.g. ["Go2", "Thunderstrike"].
    Returns:
        Tuple[List[GNSSData], np.ndarray]: The tracks in robot_names order, and the origin's latitude (deg), longitude
            (deg) and altitude (m).
    """
    dataset_path: str = str(Path('/media') / getpass.getuser() / 'T73' / 'Constellation_Dataset' / dataset_seq)
    return ConstellationDataLoaderSLAM._load_gnss_and_origin(dataset_path, robot_names)

def gnss_to_gt_data_ROMAN(gnss_list: List[GNSSData], origin: np.ndarray) -> List[OdometryData]:
    """
    Converts GNSS tracks from load_gnss_ROMAN into ground truth in the ENU frame centered at origin, with identity
    orientations as GNSS records none.

    Args:
        gnss_list (List[GNSSData]): The tracks, each with its robot's name as frame_id.
        origin (np.ndarray): Latitude (deg), longitude (deg) and altitude (m) of the ENU origin.
    Returns:
        List[OdometryData]: Each track's ground truth, in gnss_list order.
    """
    return [gnss.to_PathData('enu', origin).to_OdometryData('enu', gnss.frame_id + '/gps') for gnss in gnss_list]

def load_gt_data_ROMAN(dataset_seq: str, robot_names: List[str]) -> List[OdometryData]:
    """
    Load ground truth positions for a set of robots from their GNSS tracks in the shared ENU frame, as
    MeronomyGraph's Constellation dataloader reads them.

    Returns:
        List of OdometryData in the same order as robot_names, in ENU frame.
    """
    return gnss_to_gt_data_ROMAN(*load_gnss_ROMAN(dataset_seq, robot_names))

def make_viz_config() -> RobotGroupViz:
    """Builds the Constellation robot display config, without a background image."""
    name_map: Dict[str, str] = {
        "Go2": "UGV",
        "Thunderstrike": "UAV",
    }
    robot_name_to_color: Dict[str, str] = {
        "UGV": "#1EE15F",
        "UAV": "#F0F02A",
    }
    return RobotGroupViz(
        name_map=name_map,
        robot_name_to_color=robot_name_to_color,
        image_path=None,
        image_x_edge=None,
        image_extent_offsets=None,
    )
