import getpass
import sys
from pathlib import Path
from robotdataprocess import OdometryData
from robotdataprocess.eval.RobotGroup import RobotGroupViz
from typing import Dict, List

sys.path.insert(0, str(Path('/home') / getpass.getuser() / 'Research' / 'ROMAN_DEVEL'))
from MeronomyGraph.data_loading.constellation import ConstellationDataLoaderSLAM

def load_gt_data_ROMAN(dataset_seq: str, robot_names: List) -> List[OdometryData]:
    """
    Load ground truth positions for a set of robots from their GNSS tracks in the shared ENU frame, both as
    MeronomyGraph's Constellation dataloader reads them, so each version's track source and ENU origin match its
    results. Orientations are identity, as GNSS records none.

    Returns:
        List of OdometryData in the same order as robot_names, in ENU frame.
    """
    dataset_path = str(Path('/media') / getpass.getuser() / 'T73' / 'Constellation_Dataset' / dataset_seq)
    origin = ConstellationDataLoaderSLAM._enu_origin(dataset_path)

    gt_data_list: List[OdometryData] = []
    for rn in robot_names:
        gnss = ConstellationDataLoaderSLAM._load_gnss(dataset_path, rn)
        gt_data_list.append(gnss.to_PathData('enu', origin).to_OdometryData('enu', rn + '/gps'))
    return gt_data_list

def make_viz_config() -> RobotGroupViz:
    """Builds the Constellation robot display config, without a background image."""
    name_map: Dict = {
        "Go2": "UGV",
        "Thunderstrike": "UAV",
    }
    robot_name_to_color: Dict = {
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
