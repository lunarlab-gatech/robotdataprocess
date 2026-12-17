from robotdataprocess.eval.RobotGroup import RobotGroupViz
from typing import Dict

def make_viz_config() -> RobotGroupViz:
    """Builds the Constellation robot display config, without a background image, for single-run and V1.7's runs."""
    name_map: Dict[str, str] = {
        "Go2": "UGV",
        "Thunderstrike": "UAV",
        "Go2_Run0": "UGV Run 0",
        "Go2_Run1": "UGV Run 1",
        "Thunderstrike_Run0": "UAV Run 0",
        "Thunderstrike_Run1": "UAV Run 1",
    }
    robot_name_to_color: Dict[str, str] = {
        "UGV": "#1EE15F",
        "UAV": "#F0F02A",
        "UGV Run 0": "#D53C34",
        "UGV Run 1": "#FF9500",
        "UAV Run 0": "#2B5EC5",
        "UAV Run 1": "#8AE4F2",
    }
    return RobotGroupViz(
        name_map=name_map,
        robot_name_to_color=robot_name_to_color,
        image_path=None,
        image_x_edge=None,
        image_extent_offsets=None,
    )
