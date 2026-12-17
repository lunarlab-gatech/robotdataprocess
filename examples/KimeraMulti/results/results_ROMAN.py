import getpass
import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from robotdataprocess.eval.GroundTruthLoader import GroundTruthLoader
from robotdataprocess.eval.RobotGroup import RobotGroup, RobotGroupViz
from robotdataprocess.eval.SLAMEvaluator import SLAMEvaluator
from robotdataprocess.eval.SLAMMethod import SLAMMethod

DATASET_NAME = "kimera_multi"
TUNNELS_SEQ = "campus_tunnels_1207_compressed"
HYBRID_SEQ = "campus_hybrid_1208_compressed"
OUTDOOR_SEQ = "campus_outdoor_1014_compressed"

TUNNELS_ROBOTS = ("acl_jackal", "acl_jackal2", "sparkal1", "sparkal2", "hathor", "thoth", "apis", "sobek")
HYBRID_ROBOTS = ("acl_jackal", "acl_jackal2", "sparkal1", "sparkal2", "hathor", "thoth", "apis", "sobek")
OUTDOOR_ROBOTS = ("acl_jackal", "acl_jackal2", "sparkal1", "sparkal2", "hathor", "thoth")

def make_viz_config() -> RobotGroupViz:
    """Builds the Kimera-Multi robot display config, shared across every grouping (no background image)."""
    robot_name_to_color: Dict = {
        "acl_jackal": "#FFA501",
        "acl_jackal2": "#FF0101",
        "sparkal1": "#008000",
        "sparkal2": "#0014FF",
        "hathor": "#00FFFF",
        "thoth": "#FF00FF",
        "apis": "#808080",
        "sobek": "#FF7700",
    }
    return RobotGroupViz(
        name_map=None,
        robot_name_to_color=robot_name_to_color,
        image_path=None,
        image_x_edge=None,
        image_extent_offsets=None,
    )

def main():
    """
    Generate all evaluation figures and tables for the Kimera-Multi dataset, grouped the way the
    Kimera-Multi paper does -- by robot count, not by dataset sequence -- so each grouping call
    below spans whichever sequences it needs.

    See :meth:`SLAMEvaluator.run_evaluation` for the outputs produced.
    """

    methods = [SLAMMethod("ROMAN_O", "ROMAN", "ROMAN_O", "#1f77b4"),
               SLAMMethod("MG_TS_SM", "MeronomyGraph", "MG_TS_SM", "#ff7f0e"),
               SLAMMethod("MG_SM", "MeronomyGraph (HMO)", "MG_SM", "#2ca02c")]
    viz_config = make_viz_config()

    user = getpass.getuser()
    figures_base_dir = Path('/home/' + user + '/Research/robotdataprocess/figures')
    roman_root = Path('/home/' + user + '/Research/ROMAN_DEVEL')
    critical_invocation_params = {"use_lidar": False, "use_gt_odom": False}
    load_gt_data = GroundTruthLoader({seq: DATASET_NAME for seq in (TUNNELS_SEQ, HYBRID_SEQ, OUTDOOR_SEQ)},
                                     Path('/media') / user / 'T73')

    # The four single-robot tunnel groups -- all from the same sequence.
    easy = SLAMEvaluator.make_robot_groups(DATASET_NAME, TUNNELS_SEQ,
        [("acl_jackal",), ("acl_jackal2",), ("sparkal1",), ("sparkal2",)], viz_config)

    # The full-robot-set group from each sequence. Labeled explicitly: tunnels and hybrid share
    # the same 8 robots, so the default group_label would collide between them.
    medium = [
        RobotGroup(robots=TUNNELS_ROBOTS, dataset_name=DATASET_NAME, dataset_seq=TUNNELS_SEQ, label="tunnels", viz_config=viz_config),
        RobotGroup(robots=HYBRID_ROBOTS, dataset_name=DATASET_NAME, dataset_seq=HYBRID_SEQ, label="hybrid", viz_config=viz_config),
        RobotGroup(robots=OUTDOOR_ROBOTS, dataset_name=DATASET_NAME, dataset_seq=OUTDOOR_SEQ, label="outdoor", viz_config=viz_config),
    ]

    # The three remaining 2-3 robot groups, spanning the hybrid and outdoor sequences.
    difficult = [
        RobotGroup(robots=("acl_jackal", "acl_jackal2", "sparkal1"), dataset_name=DATASET_NAME, dataset_seq=HYBRID_SEQ,
                   label=SLAMEvaluator.group_label(("acl_jackal", "acl_jackal2", "sparkal1")), viz_config=viz_config),
        RobotGroup(robots=("sparkal2", "hathor"), dataset_name=DATASET_NAME, dataset_seq=HYBRID_SEQ,
                   label=SLAMEvaluator.group_label(("sparkal2", "hathor")), viz_config=viz_config),
        RobotGroup(robots=("acl_jackal", "acl_jackal2"), dataset_name=DATASET_NAME, dataset_seq=OUTDOOR_SEQ,
                   label=SLAMEvaluator.group_label(("acl_jackal", "acl_jackal2")), viz_config=viz_config),
    ]

    for output_name, robot_groups in [("Easy", easy), ("Medium", medium), ("Difficult", difficult)]:
        SLAMEvaluator.run_evaluation(roman_root, Path(DATASET_NAME) / output_name, methods, robot_groups,
                                 critical_invocation_params, figures_base_dir, load_gt_data,
                                 failure_extent_fraction=0.10)

if __name__ == "__main__":
    main()
