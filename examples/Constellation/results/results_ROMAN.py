from robotdataprocess.eval.RobotGroup import RobotGroupViz
from typing import Dict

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
