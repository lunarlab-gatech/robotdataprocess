import getpass
import itertools
import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from robotdataprocess.eval.GroundTruthLoader import GroundTruthLoader
from robotdataprocess.eval.RobotGroup import RobotGroupViz
from robotdataprocess.eval.SLAMEvaluator import SLAMEvaluator
from robotdataprocess.eval.SLAMMethod import SLAMMethod

def make_viz_config(dataset_seq: str) -> RobotGroupViz:
    """Builds the HERCULES environment image / robot display config for one dataset_seq."""
    user = getpass.getuser()
    image_path = '/media/' + user + '/T73/Hercules_datasets/' + dataset_seq + '/data/environment.png'
    if dataset_seq in "V2.3.AP":  x_edge = 350
    elif dataset_seq in "V2.4.C": x_edge = 300
    elif dataset_seq in "V2.3.AC": x_edge = 500
    elif dataset_seq in "V2.4.F": x_edge = 150
    elif dataset_seq in "SmallTownSequence": x_edge = 150
    else:
        raise RuntimeError(f"x_edge not defined for {dataset_seq}.")

    name_map: Dict = {
        "Husky1": "UGV1",
        "Husky2": "UGV2",
        "Drone1": "UAV1",
        "Drone2": "UAV2"
    }
    robot_name_to_color: Dict = {
        "UGV1": "#1EE15F",
        "UGV2": "#E11E28",
        "UAV1": "#F0F02A",
        "UAV2": "#1B0ED5",
    }
    return RobotGroupViz(
        name_map=name_map,
        robot_name_to_color=robot_name_to_color,
        image_path=image_path,
        image_x_edge=x_edge,
        image_extent_offsets=None,
    )

def main():
    """
    Generate all evaluation figures and tables for the HERCULES dataset.

    See :meth:`SLAMEvaluator.run_evaluation` for the outputs produced.
    """
    all_robots = ["Husky1", "Husky2", "Drone1", "Drone2"]
    robot_groups = list(itertools.combinations(all_robots, 2))
    methods = [SLAMMethod("ROMAN_O", "ROMAN", "ROMAN_O", "#1f77b4"), # "ROMAN_O"
               SLAMMethod("MG_TS_SM", "MeronomyGraph", "MG_TS_SM", "#ff7f0e"),
               SLAMMethod("MG_SM", "MeronomyGraph (HMO)", "MG_SM", "#2ca02c")]
    dataset_seq = "V2.4.C"
    viz_config = make_viz_config(dataset_seq)

    user = getpass.getuser()
    figures_base_dir = Path('/home/' + user + '/Research/robotdataprocess/figures')
    roman_root = Path('/home/' + user + '/Research/ROMAN_DEVEL')
    critical_invocation_params = {"use_lidar": False, "use_gt_odom": False}
    load_gt_data = GroundTruthLoader({dataset_seq: "hercules"}, Path('/media') / user / 'T73')

    robot_groups = SLAMEvaluator.make_robot_groups("hercules", dataset_seq, robot_groups, viz_config)
    SLAMEvaluator.run_evaluation(roman_root, Path("hercules") / dataset_seq, methods, robot_groups,
                             critical_invocation_params, figures_base_dir, load_gt_data, failure_extent_fraction=0.10)

if __name__ == "__main__":
    main()
