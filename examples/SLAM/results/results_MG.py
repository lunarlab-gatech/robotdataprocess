import cProfile
from enum import Enum
import getpass
import importlib.util
import itertools
import sys
from pathlib import Path
from types import ModuleType
from typing import Callable, Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from robotdataprocess.eval.GroundTruthLoader import GroundTruthLoader
from robotdataprocess.eval.RobotGroup import RobotGroup
from robotdataprocess.eval.SLAMEvaluator import SLAMEvaluator, FigureOutputLevel
from robotdataprocess.eval.SLAMMethod import SLAMMethod

_EXAMPLES_DIR = Path(__file__).parent.parent.parent

def _load_results_ROMAN_module(name: str, path: Path) -> ModuleType:
    """
    Loads one dataset's results_ROMAN.py, for its make_viz_config, under a distinct module name since they share
    the filename.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_airmuseum = _load_results_ROMAN_module("airmuseum_results_ROMAN", _EXAMPLES_DIR / "AirMuseum" / "results" / "results_ROMAN.py")
_hercules = _load_results_ROMAN_module("hercules_results_ROMAN", _EXAMPLES_DIR / "Hercules" / "results" / "results_ROMAN.py")
_kimera_multi = _load_results_ROMAN_module("kimera_multi_results_ROMAN", _EXAMPLES_DIR / "KimeraMulti" / "results" / "results_ROMAN.py")
_constellation = _load_results_ROMAN_module("constellation_results_ROMAN", _EXAMPLES_DIR / "Constellation" / "results" / "results_ROMAN.py")

class GroupingMode(Enum):
    """
    Whether to align all of a sequence's robots together (``GLOBAL``), or evaluate every pair
    separately, either for one selected sequence (``PAIRWISE_SEQ``) or for every sequence of every
    dataset (``PAIRWISE_EVERY``).
    """
    GLOBAL = 0
    PAIRWISE_SEQ = 1
    PAIRWISE_EVERY = 2

def _make_groups(dataset_name: str, seqs: List[tuple], mode: GroupingMode) -> List[RobotGroup]:
    """
    Builds one dataset's ``RobotGroup``\\ s from a list of ``(dataset_seq, seq_label, robots,
    viz_config, excluded_pairs)`` entries: one all-robots-aligned group per entry under
    ``GroupingMode.GLOBAL``, or one group per pair under either pairwise mode (skipping any
    pair listed in ``excluded_pairs``, e.g. pairs with no ground-truth overlap, which would make
    evaluating them unfair -- each pair is sorted before comparing, so ``excluded_pairs`` entries
    don't need to match a particular order). ``seq_label`` is a short display name for
    ``dataset_seq`` (they may be the same string). Every label starts with
    ``"<dataset_name>_<seq_label>"``, with the pair's abbreviation appended under either pairwise
    mode, since sequences sharing a robot roster would otherwise collide.
    """
    groups = []
    for dataset_seq, seq_label, robots, viz_config, excluded_pairs in seqs:
        base_label = f"{dataset_name}\n{seq_label}"
        sorted_excluded_pairs = {tuple(sorted(p)) for p in excluded_pairs}
        if mode == GroupingMode.GLOBAL:
            groups.append(RobotGroup(robots=robots, dataset_name=dataset_name, dataset_seq=dataset_seq,
                                      label=base_label, viz_config=viz_config))
        else:
            for pair in itertools.combinations(sorted(robots), 2):
                if pair in sorted_excluded_pairs:
                    continue
                label = f"{base_label}\n{SLAMEvaluator.group_label(pair)}"
                groups.append(RobotGroup(robots=pair, dataset_name=dataset_name, dataset_seq=dataset_seq,
                                          label=label, viz_config=viz_config))
    return groups

def _make_airmuseum_groups(mode: GroupingMode) -> List[RobotGroup]:
    """Builds AirMuseum's robot groups per scenario: all 4 robots aligned, or all 6 pairs."""
    robots = ("drone", "robotA", "robotB", "robotC")
    scenario3_excluded_pairs = [("robotA", "robotC")] # No Overlap
    scenario4_excluded_pairs = [("drone", "robotA")]  # No Overlap
    scenario5_excluded_pairs = [] # All overlap
    seqs = [
        ("Scenario3", "Scenario3", robots, _airmuseum.make_viz_config("Scenario3"), scenario3_excluded_pairs),
        ("Scenario4", "Scenario4", robots, _airmuseum.make_viz_config("Scenario4"), scenario4_excluded_pairs),
        ("Scenario5", "Scenario5", robots, _airmuseum.make_viz_config("Scenario5"), scenario5_excluded_pairs),
    ]
    return _make_groups("airmuseum", seqs, mode)

def _make_hercules_groups(mode: GroupingMode) -> List[RobotGroup]:
    """Builds HERCULES's robot groups per scenario: all 4 robots aligned, or all 6 pairs."""
    robots = ("Husky1", "Husky2", "Drone1", "Drone2")
    excluded_pairs = [] # All overlap
    seqs = [
        ("V2.4.C", "City", robots, _hercules.make_viz_config("V2.4.C"), excluded_pairs),
        ("V2.3.AP", "Desert-Perimeter", robots, _hercules.make_viz_config("V2.3.AP"), excluded_pairs),
        ("V2.3.AC", "Desert-Center", robots, _hercules.make_viz_config("V2.3.AC"), excluded_pairs),
        ("V2.4.F", "Forest", robots, _hercules.make_viz_config("V2.4.F"), excluded_pairs),
    ]
    return _make_groups("hercules", seqs, mode)

def _make_kimera_multi_groups(mode: GroupingMode) -> List[RobotGroup]:
    """
    Builds Kimera-Multi's robot groups per sequence: all robots aligned (8 for tunnels/hybrid,
    6 for outdoor), or every pair (28 pairs for tunnels/hybrid, 15 for outdoor), minus pairs with
    no ground-truth overlap.
    """
    viz_config = _kimera_multi.make_viz_config()
    eight_robots = ("acl_jackal", "acl_jackal2", "sparkal1", "sparkal2", "hathor", "thoth", "apis", "sobek")
    six_robots = ("acl_jackal", "acl_jackal2", "sparkal1", "sparkal2", "hathor", "thoth")
    tunnels_excluded_pairs = [] # All Overlap
    hybrid_excluded_pairs = [("acl_jackal", "apis"), ("acl_jackal", "sobek")]        # Very little Overlap
    outdoor_excluded_pairs = [("acl_jackal", "sparkal1"), ("acl_jackal2", "hathor"), # Very little Overlap
                              ("acl_jackal2", "thoth"),                              # No Overlap
                              ("sparkal1", "hathor"),                                # Very little Overlap
                              ("sparkal1", "thoth")]                                 # No Overlap
    seqs = [
        ("campus_tunnels_1207_compressed", "tunnels", eight_robots, viz_config, tunnels_excluded_pairs),
        ("campus_hybrid_1208_compressed", "hybrid", eight_robots, viz_config, hybrid_excluded_pairs),
        ("campus_outdoor_1014_compressed", "outdoor", six_robots, viz_config, outdoor_excluded_pairs),
    ]
    return _make_groups("kimera_multi", seqs, mode)

def _make_constellation_groups(mode: GroupingMode) -> List[RobotGroup]:
    """
    Builds Constellation's robot groups per version: its 2 robots aligned (also its single pair), or for V1.7 its two
    runs of each robot aligned, or all 6 pairs.
    """
    robots = ("Go2", "Thunderstrike")
    runs = ("Go2_Run0", "Go2_Run1", "Thunderstrike_Run0", "Thunderstrike_Run1")
    excluded_pairs = [] # All overlap
    seqs = [
        ("V1.0", "V1.0", robots, _constellation.make_viz_config(), excluded_pairs),
        ("V1.1", "V1.1", robots, _constellation.make_viz_config(), excluded_pairs),
        ("V1.3", "V1.3", robots, _constellation.make_viz_config(), excluded_pairs),
        ("V1.7", "V1.7", runs, _constellation.make_viz_config(), excluded_pairs),
    ]
    return _make_groups("constellation", seqs, mode)

def main():
    """
    Evaluates dataset-sequence scenarios across AirMuseum, HERCULES, and Kimera-Multi in a
    single run_evaluation call -- unlike each dataset's own results_ROMAN.py, which instead
    groups only some of a dataset sequence's robots together at a time. Under
    ``GroupingMode.GLOBAL``, all robots of all sequences of all three datasets are aligned
    together. Under ``GroupingMode.PAIRWISE_SEQ``, a single dataset and sequence is selected instead,
    with every robot pair of that sequence its own group; ``GroupingMode.PAIRWISE_EVERY`` does the
    same for every sequence of all three datasets at once. Requires AirMuseum's "ROMAN_O_SM"
    results directory to be renamed/aliased to "ROMAN_O" beforehand, to match
    HERCULES/Kimera-Multi's run name.

    See :meth:`SLAMEvaluator.run_evaluation` for the outputs produced.
    """
    mode = GroupingMode.PAIRWISE_SEQ
    only_heterogeneous = False
    all_dir_name = "heterogeneous" if only_heterogeneous else "all"

    if mode == GroupingMode.GLOBAL or mode == GroupingMode.PAIRWISE_EVERY:
        robot_groups = (_make_constellation_groups(mode) )#_make_hercules_groups(mode) + _make_airmuseum_groups(mode))
                        # + _make_kimera_multi_groups(mode) + _make_constellation_groups(mode))
        output_dir = Path(all_dir_name) / mode.name.lower()
    elif mode == GroupingMode.PAIRWISE_SEQ:
        dataset_name = "constellation"
        dataset_seq = "V1.7"
        group_fns_by_dataset_name: Dict[str, Callable[[GroupingMode], List[RobotGroup]]] = {
            "airmuseum": _make_airmuseum_groups,
            "hercules": _make_hercules_groups,
            "kimera_multi": _make_kimera_multi_groups,
            "constellation": _make_constellation_groups,
        }
        robot_groups = [g for g in group_fns_by_dataset_name[dataset_name](mode) if g.dataset_seq == dataset_seq]
        output_dir = Path(all_dir_name) / mode.name.lower() / dataset_name / dataset_seq

    if only_heterogeneous:
        robot_groups = [g for g in robot_groups if not all("drone" in r.lower() for r in g.robots)
                                                and any("drone" in r.lower() for r in g.robots)]

    dataset_name_by_seq = {group.dataset_seq: group.dataset_name for group in robot_groups}

    max_size_40 = {"submap_align_params.submap_max_size": 40}
    methods = [#SLAMMethod("SLIDEMATCH", "SlideMatch", "SLIDEMATCH", "#621D13"),
               #SLAMMethod("SLIDEGRAPH", "SlideGraph", "SLIDEGRAPH", "#D53C34"),
               #SLAMMethod("ROMAN_O", "ROMAN", "ROMAN_O", "#FF9500"),
               #SLAMMethod("MG_SM", "MeronomyMatcher (No POA - One Stage)", "MG_SM", "#12C1CA"),
               #SLAMMethod("MG_TS_SM", "MeronomyMatcher (No POA - Two Stage)", "MG_TS_SM", ""),
               SLAMMethod("MG_TS_POA_POST_3r_SM", "MeronomyMatcher", "MG_TS_POA_POST_3r_SM", "#2B5EC5"),]

    user = getpass.getuser()
    figures_base_dir = Path('/home/' + user + '/Desktop/robotdataprocess_results')
    roman_root = Path('/home/' + user + '/Research/constellation-nexus/codebases/meronomygraph_ros2_ws/src/'
                      'meronomygraph_ros2/MeronomyGraph')
    critical_invocation_params = {"use_lidar": False, "use_gt_odom": False}

    SLAMEvaluator.run_evaluation(roman_root, output_dir, methods, robot_groups,
                             critical_invocation_params, figures_base_dir,
                             GroundTruthLoader(dataset_name_by_seq, Path('/media') / user / 'T73'),
                             failure_extent_fraction=0.10,
                             figure_output_level=FigureOutputLevel.EVERY)

if __name__ == "__main__":
    if "--profile" in sys.argv:
        profiler = cProfile.Profile()
        profiler.enable()
        main()
        profiler.disable()
        profiler.dump_stats("profile.out")
    else:
        main()
