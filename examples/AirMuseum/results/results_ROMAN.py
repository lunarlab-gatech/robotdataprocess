import getpass
import itertools
import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from robotdataprocess.eval.GroundTruthLoader import GroundTruthLoader
from robotdataprocess.eval.RobotGroup import RobotGroupViz
from robotdataprocess.eval.SLAMEvaluator import SLAMEvaluator, FigureOutputLevel
from robotdataprocess.eval.SLAMMethod import SLAMMethod

def make_viz_config(dataset_seq: str) -> RobotGroupViz:
    """Builds the AirMuseum robot display config (no background image) for one dataset_seq."""
    if dataset_seq == "Scenario3":   yaw_rotation_deg: float = 25.0
    elif dataset_seq == "Scenario4": yaw_rotation_deg = 220.0
    else:                            yaw_rotation_deg = 280.0

    robot_name_to_color: Dict = {
        "drone": "#FFA501",
        "robotA": "#FF0101",
        "robotB": "#008000",
        "robotC": "#0014FF",
    }
    return RobotGroupViz(
        name_map=None,
        robot_name_to_color=robot_name_to_color,
        image_path=None,
        image_x_edge=None,
        image_extent_offsets=None,
        yaw_rotation_deg=yaw_rotation_deg,
    )

def main():
    """
    Generate all evaluation figures and tables for the AirMuseum dataset.

    See :meth:`SLAMEvaluator.run_evaluation` for the outputs produced.
    """

    all_robots = ["drone", "robotA", "robotB", "robotC"]
    robot_groups = list(itertools.combinations(all_robots, 2))
    methods = [SLAMMethod("ROMAN_O", "ROMAN", "ROMAN_O", "#1f77b4"), # "MG_TS_SM", "MG_SM"
               SLAMMethod("MG_TS_SM", "MeronomyGraph", "MG_TS_SM", "#ff7f0e"),
               SLAMMethod("MG_SM", "MeronomyGraph (HMO)", "MG_SM", "#2ca02c")]
    dataset_seq = "Scenario3"
    viz_config = make_viz_config(dataset_seq)

    user = getpass.getuser()
    figures_base_dir = Path('/home/' + user + '/Research/robotdataprocess/figures')
    roman_root = Path('/home/' + user + '/Research/ROMAN_DEVEL')
    critical_invocation_params = {"use_lidar": False, "use_gt_odom": False}
    load_gt_data = GroundTruthLoader({dataset_seq: "airmuseum"}, Path('/media') / user / 'T73')

    robot_groups = SLAMEvaluator.make_robot_groups("airmuseum", dataset_seq, robot_groups, viz_config)
    SLAMEvaluator.run_evaluation(roman_root, Path("TEMP") / dataset_seq, methods, robot_groups,
                             critical_invocation_params, figures_base_dir, load_gt_data, failure_extent_fraction=0.10,
                             figure_output_level=FigureOutputLevel.ESSENTIAL)

if __name__ == "__main__":
    main()
