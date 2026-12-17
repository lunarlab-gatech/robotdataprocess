import matplotlib
matplotlib.use('Agg')

import contextlib
from decimal import Decimal
import fitz
import io
import itertools
from matplotlib.colors import to_rgba
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path
from robotdataprocess import CoordinateFrame, LoopClosureData, LoopClosureFilterMode, OdometryData, PathData, TableData
from robotdataprocess.data_types.LoopClosureData.LoopClosureDataResult import LoopClosureDataResult
from robotdataprocess.data_types.SLAMData import SLAMData
from robotdataprocess.eval.RobotGroup import RobotGroup, RobotGroupViz
from robotdataprocess.eval.SLAMEvaluator import FigureOutputLevel, SLAMEvaluator
from robotdataprocess.eval.SLAMEvaluatorResult import SLAMResult
from robotdataprocess.eval.SLAMMethod import SLAMMethod
from robotdataprocess.utils.visualization_utils import darken_color
from scipy.spatial.transform import Rotation as R
import seaborn as sns
import tempfile
from test_SLAMData import _FakeSystemParams
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple
import unittest
import unittest.mock

SLAM_EVALUATOR_MODULE = 'robotdataprocess.eval.SLAMEvaluator'
GT_NUM_POSES: Dict[str, int] = {'robotA': 12, 'robotB': 10, 'robotC': 11}


def _gt_yaws(robot: str) -> np.ndarray:
    """Per-pose yaw of the planar-rotation robots (robotA, robotB)."""
    t: np.ndarray = np.arange(GT_NUM_POSES[robot], dtype=float)
    return 0.15 * t if robot == 'robotA' else 1.0 - 0.1 * t


def _gt_arrays(robot: str) -> Tuple[np.ndarray, np.ndarray, R]:
    """Ground-truth (timestamps, positions, rotations) of a synthetic robot: a long, curving, climbing path.

    robotA/robotB only yaw; robotC also rolls and pitches, so its rotations don't commute with the others'.
    """
    t: np.ndarray = np.arange(GT_NUM_POSES[robot], dtype=float)
    if robot == 'robotA':
        positions = np.stack([1.5 * t, 2.0 + np.sin(0.7 * t), 0.1 * t], axis=1)
    elif robot == 'robotB':
        positions = np.stack([-1.0 + 0.8 * t, 5.0 - 1.2 * t, 0.5 + 0.05 * t ** 2 / 10], axis=1)
    else:
        positions = np.stack([4.0 + 0.5 * t, -3.0 + 0.9 * t, 1.0 + 0.2 * np.sin(t)], axis=1)
        rotations = R.from_euler('z', 0.3 * t) * R.from_euler('x', 0.4 * np.sin(t)) * R.from_euler('y', 0.1 * t)
        return t, positions, rotations
    return t, positions, R.from_euler('z', _gt_yaws(robot))


def _gt_odometry(robot: str) -> OdometryData:
    """Ground-truth OdometryData for one synthetic robot."""
    t, positions, rotations = _gt_arrays(robot)
    return OdometryData('map', robot, t, positions, rotations.as_quat(), CoordinateFrame.NONE)


def _load_gt(dataset_seq: str, robot_names: List[str]) -> List[OdometryData]:
    """``load_gt_data_fn`` over the synthetic robots (the sequence is ignored)."""
    gt_list: List[OdometryData] = []
    for robot in robot_names:
        gt_list.append(_gt_odometry(robot))
    return gt_list


def _est_arrays(robot: str, noise: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate of one robot: GT in a rotated/shifted frame plus a deterministic non-rigid wobble, cropped in time."""
    t, positions, rotations = _gt_arrays(robot)
    offset_rot = R.from_euler('z', 30.0, degrees=True)
    wobble = noise * np.stack([np.cos(1.3 * t), np.sin(0.9 * t), np.where(np.arange(len(t)) % 2 == 0, 0.5, -0.5)], axis=1)
    est_positions = offset_rot.apply(positions + wobble) + np.array([3.0, -2.0, 1.0])
    if robot == 'robotC':
        est_quats = (offset_rot * rotations * R.from_euler('z', 0.4 * noise * np.sin(t))).as_quat()
    else:
        est_quats = (offset_rot * R.from_euler('z', _gt_yaws(robot) + 0.4 * noise * np.sin(t))).as_quat()
    # robotA's estimate starts one pose late and robotB's ends one pose early, so both get padded; robotC is complete
    keep = {'robotA': slice(1, None), 'robotB': slice(None, -1), 'robotC': slice(None)}[robot]
    return t[keep], est_positions[keep], est_quats[keep]


def _padded_est_positions(robot: str, noise: float, decimals: Optional[int] = None) -> np.ndarray:
    """Estimated positions padded to the GT time span (repeating the end pose), as make_start_and_end_times_match does."""
    _, est_pos, _ = _est_arrays(robot, noise)
    if decimals is not None:
        est_pos = np.round(est_pos, decimals)
    if robot == 'robotA':
        return np.vstack([est_pos[:1], est_pos])
    if robot == 'robotB':
        return np.vstack([est_pos, est_pos[-1:]])
    return est_pos


def _hand_merged_residuals(robots: List[str], noise: float, decimals: Optional[int] = None) -> np.ndarray:
    """Per-pose translation residuals after one SE3 fit over all robots' padded, concatenated poses."""
    gt_all = np.vstack([_gt_arrays(robot)[1] for robot in robots])
    est_all = np.vstack([_padded_est_positions(robot, noise, decimals) for robot in robots])
    rot, trans = _umeyama_se3(est_all, gt_all)
    return np.linalg.norm(gt_all - (est_all @ rot.T + trans), axis=1)


def _est_odometry(robot: str, noise: float) -> OdometryData:
    """Estimated OdometryData of one synthetic robot."""
    t, positions, quats = _est_arrays(robot, noise)
    return OdometryData('map', robot, t, positions, quats, CoordinateFrame.NONE)


def _umeyama_se3(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rotation and translation (no scale) best mapping ``src`` points onto ``dst``, by SVD."""
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    cov = (dst - mu_dst).T @ (src - mu_src) / len(src)
    u, _, vt = np.linalg.svd(cov)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1
    rot = u @ sign @ vt
    return rot, mu_dst - rot @ mu_src


def _lc(names: List[Tuple[str, str]], trans_err: List[float], rot_err: List[float]) -> LoopClosureData:
    """LoopClosureData with preset errors labelled at the 1 m / 5 deg target box."""
    n: int = len(names)
    stamps = np.array([Decimal(i) for i in range(n)], dtype=object)
    lc = LoopClosureData(stamps, stamps, list(names), np.zeros((n, 3)), np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)))
    lc.results = LoopClosureDataResult(np.array(trans_err, dtype=np.float64), np.array(rot_err, dtype=np.float64))
    lc.label_successful(1.0, 5.0)
    return lc


def _offsets(collection) -> np.ndarray:
    """Plain float (N, 2) array of a scatter collection's points."""
    return np.asarray(collection.get_offsets(), dtype=float).reshape(-1, 2)


def _capture_closed_figures(test: unittest.TestCase) -> list:
    """Patches SLAMEvaluator's ``plt.close`` so figures stay inspectable; returns the list of closed figures."""
    closed: list = []
    patcher = unittest.mock.patch(f'{SLAM_EVALUATOR_MODULE}.plt.close', side_effect=closed.append)
    patcher.start()
    test.addCleanup(patcher.stop)
    test.addCleanup(plt.close, 'all')
    return closed


def _stdout_lines(text: str, needle: str) -> List[str]:
    """Lines of ``text`` containing ``needle``."""
    lines: List[str] = []
    for line in text.splitlines():
        if needle in line:
            lines.append(line)
    return lines


def _table_rows(tex: str) -> List[str]:
    """The tabular rows (lines ending in ``\\\\``) of a LaTeX table file, stripped."""
    rows: List[str] = []
    for line in tex.splitlines():
        if line.strip().endswith('\\\\'):
            rows.append(line.strip())
    return rows


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestGroupLabelLock(unittest.TestCase):
    """Locks SLAMEvaluator.group_label/label_to_filename/make_robot_groups."""

    def test_group_label_cases(self):
        cases = [
            (("Husky1", "Drone1"), "H1-D1"),
            (("acl_jackal", "acl_jackal2"), "AJ-AJ2"),
            (("robotA", "robotB"), "RA-RB"),
            (("apis",), "A"),
            (("x",), "X"),
            (("X",), "X"),
            (("___7",), "_7"),
            (("sparkal_2", "Drone10"), "S2-D10"),
            (("HUSKY", "a1b2"), "HY-A2"),
            (("ground-robot-12", "uav"), "GR12-U"),
            (("a_b_c1",), "ABC1"),
            (("aB", "Ab"), "AB-A"),
            ((), ""),
        ]
        for names, expected in cases:
            with self.subTest(names=names):
                self.assertEqual(SLAMEvaluator.group_label(names), expected)

    def test_label_to_filename(self):
        self.assertEqual(SLAMEvaluator.label_to_filename("H1-D1\n(2 robots)\nx"), "H1-D1_(2 robots)_x")
        self.assertEqual(SLAMEvaluator.label_to_filename("plain"), "plain")

    def test_make_robot_groups(self):
        viz = RobotGroupViz(name_map=None, robot_name_to_color={}, image_path=None, image_x_edge=None,
                            image_extent_offsets=None)
        groups = SLAMEvaluator.make_robot_groups("hercules", "V2", [["Husky2", "Drone1"], ("Husky1",)], viz)
        self.assertEqual(groups, [RobotGroup(("Husky2", "Drone1"), "hercules", "V2", "H2-D1", viz),
                                  RobotGroup(("Husky1",), "hercules", "V2", "H1", viz)])
        self.assertIsInstance(groups[0].robots, tuple)
        self.assertEqual(SLAMEvaluator.make_robot_groups("d", "s", [], viz), [])


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestCalculateMergedAteLock(unittest.TestCase):
    """Pins SLAMEvaluator.calculate_merged_ate exactly (the reference ATE implementation) on synthetic trajectories."""

    def _slam_data(self, robot_names: List[str], with_first_stage: bool) -> SLAMData:
        est: List[OdometryData] = [_est_odometry(rn, 0.05) for rn in robot_names]
        pre_opt: List[OdometryData] = [_est_odometry(rn, 0.3) for rn in robot_names] if with_first_stage else []
        params = SimpleNamespace(dataset_version='seq')
        empty = LoopClosureData([], [], [], [], [])
        return SLAMData(params, robot_names, est, empty, empty, {"align": {}, "mapping": {}, "offline_rpgo": {}}, 0.0, None,
                        pre_opt_est_trajectories=pre_opt)

    def test_two_robot_group_exact(self):
        result = SLAMEvaluator.calculate_merged_ate(self._slam_data(['robotA', 'robotB'], True), _load_gt)
        ape_t = result.merged_metrics.APE.translation_part
        np.testing.assert_allclose((ape_t.rmse, ape_t.mean, ape_t.median, ape_t.std, ape_t.min, ape_t.max, ape_t.sse),
                                   PINNED['two_merged_ape_t'], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(result.merged_metrics.APE.rotation_angle_deg.rmse, PINNED['two_merged_ape_rot'],
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(result.merged_metrics.RPE.translation_part.rmse, PINNED['two_merged_rpe_t'],
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(result.merged_metrics.RPE.rotation_angle_deg.rmse, PINNED['two_merged_rpe_rot'],
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose([m.APE.translation_part.rmse for m in result.robot_metrics], PINNED['two_robot_ape_t'],
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose([m.RPE.translation_part.rmse for m in result.robot_metrics], PINNED['two_robot_rpe_t'],
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(result.first_stage_metrics.APE.translation_part.rmse, PINNED['two_first_ape_t'],
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(result.first_stage_metrics.APE.rotation_angle_deg.rmse, PINNED['two_first_ape_rot'],
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(result.first_stage_metrics.RPE.translation_part.rmse, PINNED['two_first_rpe_t'],
                                   rtol=1e-12, atol=1e-12)

        # Per-robot aligned/GT pairs: padded to the GT's full time span, in robot order, GT untouched
        self.assertEqual([len(e.timestamps) for e in result.est_align_list], [12, 10])
        for robot, est, gt in zip(['robotA', 'robotB'], result.est_align_list, result.gt_align_list):
            t, positions, _ = _gt_arrays(robot)
            np.testing.assert_array_equal(est.timestamps.astype(float), t)
            np.testing.assert_array_equal(gt.timestamps.astype(float), t)
            np.testing.assert_allclose(gt.positions.astype(float), positions, atol=1e-12)
        # The padded first robotA pose repeats its first real estimate
        np.testing.assert_array_equal(result.est_align_list[0].positions[0].astype(float),
                                      result.est_align_list[0].positions[1].astype(float))
        np.testing.assert_allclose(result.est_align_list[0].positions[5].astype(float), PINNED['two_est_A5'],
                                   rtol=1e-12, atol=1e-12)

    def test_two_robot_group_matches_hand_alignment(self):
        result = SLAMEvaluator.calculate_merged_ate(self._slam_data(['robotA', 'robotB'], False), _load_gt)
        self.assertIsNone(result.first_stage_metrics)

        # Independent: pad as make_start_and_end_times_match does, fit one SE3 over both robots, then RMS residuals
        est_by_robot: Dict[str, np.ndarray] = {}
        est_quat_by_robot: Dict[str, np.ndarray] = {}
        for robot in ('robotA', 'robotB'):
            _, est_pos, est_quat = _est_arrays(robot, 0.05)
            if robot == 'robotA':
                est_pos = np.vstack([est_pos[:1], est_pos])
                est_quat = np.vstack([est_quat[:1], est_quat])
            else:
                est_pos = np.vstack([est_pos, est_pos[-1:]])
                est_quat = np.vstack([est_quat, est_quat[-1:]])
            est_by_robot[robot] = est_pos
            est_quat_by_robot[robot] = est_quat
        gt_all = np.vstack([_gt_arrays('robotA')[1], _gt_arrays('robotB')[1]])
        est_all = np.vstack([est_by_robot['robotA'], est_by_robot['robotB']])
        rot, trans = _umeyama_se3(est_all, gt_all)
        residuals = np.linalg.norm(gt_all - (est_all @ rot.T + trans), axis=1)
        self.assertAlmostEqual(result.merged_metrics.APE.translation_part.rmse, np.sqrt(np.mean(residuals ** 2)), places=10)
        self.assertAlmostEqual(result.merged_metrics.APE.translation_part.max, residuals.max(), places=10)
        robot_a_rmse = np.sqrt(np.mean(residuals[:12] ** 2))
        robot_b_rmse = np.sqrt(np.mean(residuals[12:] ** 2))
        self.assertAlmostEqual(result.robot_metrics[0].APE.translation_part.rmse, robot_a_rmse, places=10)
        self.assertAlmostEqual(result.robot_metrics[1].APE.translation_part.rmse, robot_b_rmse, places=10)

        # Independent rotation APE: angle of GT^-1 * (aligned estimate) per pose
        gt_quats = np.vstack([_gt_arrays(r)[2].as_quat() for r in ('robotA', 'robotB')])
        est_quats = np.vstack([est_quat_by_robot['robotA'], est_quat_by_robot['robotB']])
        angles = (R.from_quat(gt_quats).inv() * R.from_matrix(rot) * R.from_quat(est_quats)).magnitude()
        self.assertAlmostEqual(result.merged_metrics.APE.rotation_angle_deg.rmse,
                               np.degrees(np.sqrt(np.mean(angles ** 2))), places=8)

    def test_rigidly_moved_estimate_has_zero_ate(self):
        offset_rot = R.from_euler('xyz', [10.0, -20.0, 75.0], degrees=True)
        est_list: List[OdometryData] = []
        for robot in ('robotA', 'robotB'):
            t, positions, rotations = _gt_arrays(robot)
            est_list.append(OdometryData('map', robot, t, offset_rot.apply(positions) + [7.0, 8.0, -9.0],
                                         (offset_rot * rotations).as_quat(), CoordinateFrame.NONE))
        empty = LoopClosureData([], [], [], [], [])
        slam_data = SLAMData(SimpleNamespace(dataset_version='s'), ['robotA', 'robotB'], est_list, empty, empty,
                             {"align": {}, "mapping": {}, "offline_rpgo": {}}, 0.0, None)
        result = SLAMEvaluator.calculate_merged_ate(slam_data, _load_gt)
        self.assertLess(result.merged_metrics.APE.translation_part.rmse, 1e-9)
        self.assertLess(result.merged_metrics.APE.rotation_angle_deg.rmse, 1e-6)

    def test_rpe_delta_default_and_override(self):
        slam_data = self._slam_data(['robotA'], False)
        default = SLAMEvaluator.calculate_merged_ate(slam_data, _load_gt)
        one_meter = SLAMEvaluator.calculate_merged_ate(slam_data, _load_gt, rpe_delta=1.0)
        explicit = SLAMEvaluator.calculate_merged_ate(slam_data, _load_gt, rpe_delta=5.0)
        self.assertEqual(default.merged_metrics.RPE.translation_part.rmse, explicit.merged_metrics.RPE.translation_part.rmse)
        np.testing.assert_allclose(default.merged_metrics.RPE.translation_part.rmse, PINNED['one_rpe_t_5m'],
                                   rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(one_meter.merged_metrics.RPE.translation_part.rmse, PINNED['one_rpe_t_1m'],
                                   rtol=1e-12, atol=1e-12)
        self.assertEqual(default.merged_metrics.APE.translation_part.rmse, one_meter.merged_metrics.APE.translation_part.rmse)
        # A single robot is a self-alignment: its own metrics are the merged ones
        self.assertEqual(default.robot_metrics[0].APE.translation_part.rmse, default.merged_metrics.APE.translation_part.rmse)
        np.testing.assert_allclose(default.merged_metrics.APE.translation_part.rmse, PINNED['one_ape_t'],
                                   rtol=1e-12, atol=1e-12)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestMgMatchHistogramGridLock(unittest.TestCase):
    """Locks SLAMEvaluator._save_mg_match_histogram_grid_figure's layout, bins, and bar data."""

    def tearDown(self):
        plt.close('all')

    def _stats(self, **fields) -> Dict:
        stats: Dict = {"stage_counts": {0: 0, 1: 0, 2: 0}, "n_stage1_matches": [], "stage2_point_error": []}
        stats.update(fields)
        return stats

    def _grid(self, field: str, discrete: bool):
        table = {
            'R1': {'g1': self._stats(n_stage1_matches=[3, 1, 3, 4], stage2_point_error=[0.5, float('nan'), 2.5]), 'g2': None},
            'R2': {'g1': self._stats(n_stage1_matches=[2], stage2_point_error=[1.0]), 'g2': self._stats()},
            'R3': {'g1': None, 'g2': None},
        }
        return SLAMEvaluator._save_mg_match_histogram_grid_figure(['R1', 'R2', 'R3'], {'R1': 'Run One'}, ['g1', 'g2'],
                                                                   table, field, "Title X", discrete)

    def test_no_active_runs(self):
        fig = SLAMEvaluator._save_mg_match_histogram_grid_figure(['R1'], {}, ['g1', 'g2', 'g3'], {'R1': {'g1': None}},
                                                                 'n_stage1_matches', "T", True)
        self.assertEqual(len(fig.axes), 1)
        self.assertEqual([t.get_text() for t in fig.axes[0].texts], ["No MG match data"])
        self.assertEqual(fig.get_size_inches().tolist(), [9.0, 2.2])
        self.assertEqual(fig._suptitle.get_text(), "T")
        self.assertEqual(to_rgba(fig._suptitle.get_color()), to_rgba('#B5A060'))

    def test_discrete_bins(self):
        fig = self._grid('n_stage1_matches', True)
        # R3 has no data at all, so only R1/R2 rows are drawn
        self.assertEqual(len(fig.axes), 4)
        self.assertEqual(fig.get_size_inches().tolist(), [6.0, 4.4])
        r1g1, r1g2, r2g1, r2g2 = fig.axes
        self.assertEqual([p.get_height() for p in r1g1.patches], [1, 0, 2, 1])
        self.assertEqual([p.get_x() + p.get_width() / 2 for p in r1g1.patches], [1.0, 2.0, 3.0, 4.0])
        self.assertEqual([p.get_width() for p in r1g1.patches], [1.0] * 4)
        self.assertEqual([p.get_height() for p in r2g1.patches], [0, 1, 0, 0])
        self.assertEqual(r1g1.get_xlim(), (0.5, 4.5))
        self.assertEqual(r2g1.get_ylim(), (0.0, 2 * 1.05))
        for ax in (r1g2, r2g2):
            self.assertEqual([t.get_text() for t in ax.texts], ["---"])
            self.assertEqual(len(ax.patches), 0)
        self.assertEqual([r1g1.get_title(), r1g2.get_title(), r2g1.get_title()], ["g1", "g2", ""])
        self.assertEqual([r1g1.get_ylabel(), r2g1.get_ylabel(), r1g2.get_ylabel()], ["Run One", "R2", ""])
        np.testing.assert_array_almost_equal(r1g1.patches[0].get_facecolor(), plt.cm.viridis(0.15))
        np.testing.assert_array_almost_equal(r1g1.patches[3].get_facecolor(), plt.cm.viridis(0.85))
        self.assertEqual(fig._suptitle.get_text(), "Title X")

    def test_continuous_bins_drop_nan(self):
        fig = self._grid('stage2_point_error', False)
        r1g1, _, r2g1, _ = fig.axes
        self.assertEqual(len(r1g1.patches), 10)
        heights = [p.get_height() for p in r1g1.patches]
        self.assertEqual(heights, [1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
        self.assertEqual([p.get_height() for p in r2g1.patches], [0, 0, 1, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(r1g1.get_xlim(), (0.5, 2.5))
        self.assertAlmostEqual(r1g1.patches[0].get_width(), 0.2, places=12)

    def test_single_continuous_value_and_all_missing(self):
        table = {'R1': {'g1': self._stats(stage2_point_error=[1.0, 1.0])}}
        fig = SLAMEvaluator._save_mg_match_histogram_grid_figure(['R1'], {}, ['g1'], table, 'stage2_point_error', "T", False)
        self.assertEqual([p.get_height() for p in fig.axes[0].patches], [2])
        self.assertEqual(fig.axes[0].get_xlim(), (0.5, 1.5))
        table_nan = {'R1': {'g1': self._stats(stage2_point_error=[float('nan')])}}
        fig_nan = SLAMEvaluator._save_mg_match_histogram_grid_figure(['R1'], {}, ['g1'], table_nan, 'stage2_point_error', "T", False)
        self.assertEqual([t.get_text() for t in fig_nan.axes[0].texts], ["---"])
        self.assertEqual(len(fig_nan.axes[0].patches), 0)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestSaveMgMatchTableLock(unittest.TestCase):
    """Locks SLAMEvaluator._save_mg_match_table's summary-table cells and the PDF's page layout."""

    def test_tables_and_pages(self):
        def stats(counts: Tuple[int, int, int]) -> Dict:
            return {"stage_counts": {0: counts[0], 1: counts[1], 2: counts[2]}, "n_stage1_matches": [1, 2],
                    "n_stage2_child_clipper": [3], "n_stage2_unmatched_children_to_parents_clipper": [],
                    "n_stage2_unmatched_children_to_children_clipper": [4],
                    "stage2_point_error": [0.25]}
        slam_data_by_run = {
            'MG': {'g1': SimpleNamespace(mg_match=stats((1, 2, 3))), 'g2': SimpleNamespace(mg_match=stats((0, 0, 0)))},
            'RO': {'g1': SimpleNamespace(mg_match=None), 'g2': SimpleNamespace(mg_match=None)},
        }
        tables: List[TableData] = []
        real_style = SLAMEvaluator._style_combined_columns
        def capture(*args, **kwargs):
            tables.append(real_style(*args, **kwargs))
            return tables[-1]
        with unittest.mock.patch.object(SLAMEvaluator, '_style_combined_columns', side_effect=capture), \
             tempfile.TemporaryDirectory() as tmp_dir:
            save_path = Path(tmp_dir) / 'nested' / 'mg_match_table.pdf'
            SLAMEvaluator._save_mg_match_table(['MG', 'RO'], {'MG': 'MeronomyGraph'}, ['g1', 'g2'], slam_data_by_run, save_path)
            with fitz.open(str(save_path)) as doc:
                page_count = doc.page_count
        self.assertEqual(page_count, 6)
        counts_table, percent_table = tables
        self.assertEqual(counts_table.df.attrs["title"], "MG Match Stage Counts (1-2)")
        self.assertEqual(percent_table.df.attrs["title"], "MG Match Stage Percentages (1-2)")
        self.assertEqual(list(counts_table.df.index), ['MeronomyGraph', 'RO'])
        def texts(table: TableData) -> List[List[str]]:
            return [[''.join(s.text for s in table.df.iat[r, c]) for c in range(2)] for r in range(2)]
        self.assertEqual(texts(counts_table)[0], ["2-3", "0-0"])
        self.assertEqual(texts(counts_table)[1], ["-------", "-------"])
        self.assertEqual(texts(percent_table), [["33.3%-50.0%", "-------"], ["-------", "-------"]])
        # Neither part is ranked, so no cell is bold/underlined
        for table in tables:
            for r in range(2):
                for c in range(2):
                    self.assertTrue(all(seg.styles == [] for seg in table.df.iat[r, c]))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestLcScatterSlidesLock(unittest.TestCase):
    """Locks SLAMEvaluator._save_lc_side_by_side_figure and _save_lc_sep_figure: files, panels, points, synced limits."""

    def setUp(self):
        self.closed = _capture_closed_figures(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.save_dir: Path = Path(self.tmp.name) / 'out'
        # All-LC ranges: trans [0.1, 2], rot [1, 50]; inlier ranges: trans [0.5, 8], rot [0.4, 3]
        self.lc_list = [_lc([("a", "b")] * 2, [0.1, 2.0], [1.0, 50.0]), _lc([("a", "b")], [0.5], [0.4]),
                        _lc([("a", "b")] * 3, [0.3, 1.0, 0.2], [2.0, 4.0, 6.0]), _lc([("a", "b")] * 2, [8.0, 0.6], [3.0, 1.0])]
        self.labels = ["R1", "R1 [Inliers]", "R2", "R2 [Inliers]"]

    def test_side_by_side(self):
        SLAMEvaluator._save_lc_side_by_side_figure(("a", "b"), "A-B\n2", self.lc_list, self.labels, [0, 0, 1, 1],
                                                   ['R1', 'R2'], self.save_dir)
        self.assertEqual(sorted(p.name for p in self.save_dir.iterdir()), ['lc_side_by_side_A-B_2.pdf'])
        fig = self.closed[0]
        ax_all, ax_inlier = fig.axes
        self.assertEqual(fig.get_size_inches().tolist(), [22.0, 12.0])
        self.assertEqual((ax_all.get_title(), ax_inlier.get_title()), ("All Loop Closures", "Inlier Loop Closures"))
        for ax in (ax_all, ax_inlier):
            self.assertEqual(ax.get_xlim(), (0.1 * 0.95, 8.0 * 1.05))
            self.assertEqual(ax.get_ylim(), (0.4 * 0.95, 50.0 * 1.05))
        np.testing.assert_array_equal(_offsets(ax_all.collections[0]), [[0.1, 1.0], [2.0, 50.0]])
        np.testing.assert_array_equal(_offsets(ax_all.collections[1]), [[0.3, 2.0], [1.0, 4.0], [0.2, 6.0]])
        # Inlier panel: an empty X set then the star points, per run
        self.assertEqual([len(_offsets(c)) for c in ax_inlier.collections], [0, 1, 0, 2])
        np.testing.assert_array_equal(ax_inlier.collections[3].get_sizes(), [300])
        self.assertEqual([t.get_text() for t in ax_inlier.get_legend().get_texts()], ["R1", "R2"])
        self.assertEqual([t.get_text() for t in fig.texts], ["a / b"])

    def test_sep_all_and_inliers_only(self):
        palette = sns.color_palette("bright", 2)
        SLAMEvaluator._save_lc_sep_figure(("a", "b", "c"), "G\nX", self.lc_list, self.labels, [0, 0, 1, 1],
                                          ['R1', 'R2'], {'R1': 'Run One'}, self.save_dir)
        SLAMEvaluator._save_lc_sep_figure(("a",), "G\nX", self.lc_list, self.labels, [0, 0, 1, 1],
                                          ['R1', 'R2'], {'R1': 'Run One'}, self.save_dir, inliers_only=True)
        self.assertEqual(sorted(p.name for p in self.save_dir.iterdir()), ['lc_sep_G_X.pdf', 'lc_sep_inl_G_X.pdf'])
        fig_all, fig_inl = self.closed
        self.assertEqual(fig_all.get_size_inches().tolist(), [22.0, 11.0])
        self.assertEqual([ax.get_title() for ax in fig_all.axes], ["Run One", "R2"])
        # Each all-LC panel: run's X points, an empty X set, then its inlier stars, all in the run's color
        self.assertEqual([len(_offsets(c)) for c in fig_all.axes[0].collections], [2, 0, 1])
        self.assertEqual([len(_offsets(c)) for c in fig_all.axes[1].collections], [3, 0, 2])
        np.testing.assert_array_almost_equal(fig_all.axes[1].collections[0].get_facecolor()[0], to_rgba(palette[1], 0.8))
        np.testing.assert_array_almost_equal(fig_all.axes[1].collections[2].get_facecolor()[0],
                                             to_rgba(darken_color(palette[1]), 0.8))
        for ax in fig_all.axes:
            self.assertEqual(ax.get_xlim(), (0.1 * 0.95, 8.0 * 1.05))
            self.assertEqual(ax.get_ylim(), (0.4 * 0.95, 50.0 * 1.05))
        self.assertEqual([t.get_text() for t in fig_all.texts], ["a / b / c"])
        # Inliers-only panels: only that run's inlier stars, limits synced across inlier sets alone
        self.assertEqual([len(_offsets(c)) for c in fig_inl.axes[0].collections], [0, 1])
        np.testing.assert_array_equal(_offsets(fig_inl.axes[1].collections[1]), [[8.0, 3.0], [0.6, 1.0]])
        np.testing.assert_array_almost_equal(fig_inl.axes[0].collections[1].get_facecolor()[0],
                                             to_rgba(darken_color(palette[0]), 0.8))
        for ax in fig_inl.axes:
            self.assertEqual(ax.get_xlim(), (0.5 * 0.95, 8.0 * 1.05))
            self.assertEqual(ax.get_ylim(), (0.4 * 0.95, 3.0 * 1.05))
        self.assertEqual([t.get_text() for t in fig_inl.texts], ["a"])

    def test_group_indices_must_be_interleaved(self):
        for fn, extra in ((SLAMEvaluator._save_lc_side_by_side_figure, ()),
                          (SLAMEvaluator._save_lc_sep_figure, ({},))):
            with self.subTest(fn=fn.__name__), self.assertRaises(AssertionError) as ctx:
                fn(("a", "b"), "g", self.lc_list, self.labels, [0, 1, 0, 1], ['R1', 'R2'], *extra, self.save_dir)
            self.assertIn("got [0, 1, 0, 1], expected [0, 0, 1, 1]", str(ctx.exception))
        self.assertFalse(self.save_dir.exists())


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestSaveTrajLcCombFigureLock(unittest.TestCase):
    """Locks SLAMEvaluator._save_traj_lc_comb_figure's grid shape, per-cell scaling, and centering."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src_dir: Path = Path(self.tmp.name) / 'traj_lc'
        self.src_dir.mkdir()
        self.save_dir: Path = Path(self.tmp.name) / 'comb'

    def _write_source(self, run: str, width: float, height: float) -> None:
        doc = fitz.open()
        page = doc.new_page(width=width, height=height)
        page.insert_text((40, 60), f"Tag{run}", fontsize=20)
        doc.save(str(self.src_dir / f'traj_lc_G_1_{run}.pdf'))
        doc.close()

    def _word_boxes(self) -> Tuple[Tuple[float, float], Dict[str, Tuple[float, float]]]:
        with fitz.open(str(self.save_dir / 'traj_lc_comb_G_1.pdf')) as doc:
            self.assertEqual(doc.page_count, 1)
            page = doc[0]
            size = (page.rect.width, page.rect.height)
            words = {w[4]: (w[0], w[1]) for w in page.get_text("words")}
        return size, words

    def _expected_origin(self, i: int, ncols: int, nrows: int, width: float, height: float) -> Tuple[float, float, float]:
        cell_w, cell_h = 960.0 / ncols, 540.0 / nrows
        scale = min(cell_w / width, cell_h / height)
        row, col = divmod(i, ncols)
        return col * cell_w + (cell_w - width * scale) / 2, row * cell_h + (cell_h - height * scale) / 2, scale

    def test_grid_shapes_and_placement(self):
        sizes = {'M0': (400.0, 300.0), 'M1': (200.0, 400.0), 'M2': (960.0, 540.0), 'M3': (300.0, 300.0), 'M4': (100.0, 50.0)}
        for run, (w, h) in sizes.items():
            self._write_source(run, w, h)
        with fitz.open() as ref_doc:
            ref_page = ref_doc.new_page(width=400, height=300)
            ref_page.insert_text((40, 60), "TagM0", fontsize=20)
            ref_x0, ref_y0 = ref_page.get_text("words")[0][:2]
        for runs, (ncols, nrows) in ((['M0'], (1, 1)), (['M0', 'M1', 'M2'], (2, 2)), (['M0', 'M1', 'M2', 'M3', 'M4'], (3, 2))):
            with self.subTest(runs=runs):
                SLAMEvaluator._save_traj_lc_comb_figure("G\n1", runs, self.src_dir, self.save_dir)
                size, words = self._word_boxes()
                self.assertEqual(size, (960.0, 540.0))
                self.assertEqual(sorted(words), sorted(f"Tag{r}" for r in runs))
                for i, run in enumerate(runs):
                    x0, y0, scale = self._expected_origin(i, ncols, nrows, *sizes[run])
                    self.assertAlmostEqual(words[f"Tag{run}"][0], x0 + scale * ref_x0, delta=0.5 * scale + 0.05)
                    self.assertAlmostEqual(words[f"Tag{run}"][1], y0 + scale * ref_y0, delta=0.5 * scale + 0.05)

    def test_missing_source_raises(self):
        with self.assertRaises(Exception):
            SLAMEvaluator._save_traj_lc_comb_figure("G\n1", ['absent'], self.src_dir, self.save_dir)
        self.assertFalse((self.save_dir / 'traj_lc_comb_G_1.pdf').exists())


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestSaveAllMethodsTrajFigureArgsLock(unittest.TestCase):
    """Locks the exact visualize_2D call _save_all_methods_traj_figure makes, in both styles (latex never invoked)."""

    def test_call_arguments(self):
        est = [_gt_odometry('robotA') for _ in range(3)]
        gt = [_gt_odometry('robotB') for _ in range(2)]
        results_by_run = {'R1': SimpleNamespace(est_align_list=[est[0], est[1]]), 'R2': SimpleNamespace(est_align_list=[est[2]])}
        viz = RobotGroupViz(name_map=None, robot_name_to_color={}, image_path="bg.png", image_x_edge=12.5,
                            image_extent_offsets=(1.0, -2.0), yaw_rotation_deg=15.0)
        with unittest.mock.patch.object(PathData, 'visualize_2D') as visualize, tempfile.TemporaryDirectory() as tmp_dir:
            for clean in (False, True):
                save_dir = Path(tmp_dir) / ('clean' if clean else 'plain')
                SLAMEvaluator._save_all_methods_traj_figure(['R1', 'R2'], results_by_run, gt, "G\n1", viz,
                                                            {'R1': '#111111', 'R2': '#222222'}, {'R1': 'My_Run&1'},
                                                            save_dir, clean_style=clean)
                self.assertTrue(save_dir.is_dir())
        plain_call, clean_call = visualize.call_args_list
        for call, clean in ((plain_call, False), (clean_call, True)):
            args, kwargs = call
            self.assertEqual(len(args[0]), 5)
            for drawn, expected in zip(args[0], [est[0], est[1], est[2], gt[0], gt[1]]):
                self.assertIs(drawn, expected)
            self.assertEqual(args[1], [False, False, False, True, True])
            self.assertEqual(args[2], ['#111111', '#111111', '#222222', '#000000', '#000000'])
            expected_name = r'My\_Run\&1' if clean else 'My_Run&1'
            self.assertEqual(args[3], [expected_name, expected_name, 'R2', 'GT', 'GT'])
            self.assertEqual(kwargs, {
                'save_path': str(Path(tmp_dir) / ('clean' if clean else 'plain') / 'traj_G_1.pdf'),
                'no_background': True, 'line_width': 2.0 if clean else 1.0, 'show_grid': not clean,
                'no_border': clean, 'google_maps_scale_bar': clean, 'google_maps_scale_bar_loc': "top-right",
                'label_suffixes': False, 'gt_linestyle': "dotted" if clean else (0, (4, 1.65)),
                'exact_est_colors': clean, 'background_image_path': "bg.png", 'background_image_x_edge': 12.5,
                'background_image_extent_offsets': (1.0, -2.0), 'yaw_rotation_deg': 15.0, 'only_type1_fonts': clean,
                'figsize': (9, 6) if clean else None, 'legend_patches_above': clean, 'legend_rows': 2,
            })


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestSummaryTableDetailsLock(unittest.TestCase):
    """Locks the Average columns, heavy dividers, failure-threshold extent, and LC-context ATE ranking."""

    @staticmethod
    def _result(ate: float, num_inter_lc: int = 3) -> SLAMResult:
        metrics = unittest.mock.MagicMock()
        metrics.APE.translation_part.rmse = ate
        metrics.APE.rotation_angle_deg.rmse = ate
        metrics.RPE.translation_part.rmse = ate
        metrics.RPE.rotation_angle_deg.rmse = ate
        return SLAMResult(None, metrics, [], [], [],
                          lc_stats_by_mode={LoopClosureFilterMode.ONLY_INTER_LC: {'num_loop_closures': num_inter_lc}})

    @staticmethod
    def _cell(table: TableData, row: str, col: str) -> str:
        return ''.join(seg.text for seg in table.df.at[row, col])

    def test_ate_tables_average_is_mean_and_divider_before_it(self):
        cols = ['g1', 'g2', 'g3']
        results = {'R': {'g1': self._result(1.0), 'g2': self._result(2.0), 'g3': self._result(9.0)}}
        with unittest.mock.patch(f'{SLAM_EVALUATOR_MODULE}.TableData.to_pdf') as to_pdf, tempfile.TemporaryDirectory() as tmp_dir:
            SLAMEvaluator._save_ate_tables(['R'], cols, set(cols), {}, results, Path(tmp_dir) / 'm.pdf',
                                           {'g1': 100.0, 'g2': 100.0, 'g3': 100.0}, 10.0)
        tables = to_pdf.call_args[0][0]
        self.assertEqual(self._cell(tables[1], 'R', 'Average'), "4.000")
        self.assertEqual(self._cell(tables[0], 'R', 'Average'), "---")
        heavy = to_pdf.call_args[1]['heavy_divider_before']
        self.assertEqual([heavy(i) for i in range(5)], [False, False, False, True, False])

    def test_lc_tables_average_is_mean_and_divider_before_it(self):
        mode = LoopClosureFilterMode.ALL
        results = {'R': {}}
        for col, rate in (('g1', 10.0), ('g2', 20.0), ('g3', 90.0)):
            stats = {'success_rate': rate, 'num_successful_loop_closures': 1, 'num_loop_closures': 2}
            results['R'][col] = SLAMResult(None, None, [], [], [], lc_stats_by_mode={mode: stats}, lc_inlier_stats_by_mode={mode: stats})
        with unittest.mock.patch(f'{SLAM_EVALUATOR_MODULE}.TableData.to_pdf') as to_pdf, tempfile.TemporaryDirectory() as tmp_dir:
            SLAMEvaluator._save_lc_tables(['R'], {}, results, mode, Path(tmp_dir) / 'lc.pdf')
        tables = to_pdf.call_args[0][0]
        self.assertEqual(self._cell(tables[0], 'R', 'Average'), "40.0%")
        heavy = to_pdf.call_args[1]['heavy_divider_before']
        self.assertEqual([heavy(i) for i in range(5)], [False, False, False, True, False])

    def test_failure_threshold_uses_all_three_axes(self):
        gt = PathData('map', np.array([0.0, 1.0]), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]]),
                      np.array([[0.0, 0.0, 0.0, 1.0]] * 2), CoordinateFrame.NONE)
        self.assertEqual(SLAMEvaluator.compute_failure_threshold([gt], 0.1), 1.0)

    def test_lc_context_ate_lowest_is_best(self):
        run_names = ['R', 'M', 'S']
        results = {'R': {'g': self._result(5.0)}, 'M': {'g': self._result(3.0)}, 'S': {'g': self._result(4.0)}}
        stats = [{'success_rate': 50.0, 'num_successful_loop_closures': 1, 'num_loop_closures': 2}] * 6
        tables: List[TableData] = []
        real_make_highlighted_table = SLAMEvaluator.make_highlighted_table
        def capture(*args, **kwargs):
            tables.append(real_make_highlighted_table(*args, **kwargs))
            return tables[-1]
        with unittest.mock.patch.object(SLAMEvaluator, 'make_highlighted_table', side_effect=capture), \
             unittest.mock.patch(f'{SLAM_EVALUATOR_MODULE}.LoopClosureData.visualize_error_scatter'), \
             unittest.mock.patch(f'{SLAM_EVALUATOR_MODULE}.plt.close'), tempfile.TemporaryDirectory() as tmp_dir:
            SLAMEvaluator._save_lc_context_figure(('a', 'b'), 'g', [unittest.mock.MagicMock()] * 6, ['x'] * 6,
                                                  [0, 0, 1, 1, 2, 2], stats, results, run_names, Path(tmp_dir), 10.0)
        plt.close('all')
        ate_df = next(t.df for t in tables if list(t.df.columns) == ["RMS ATE (m)"])
        styles = {run: ate_df.at[run, "RMS ATE (m)"][0].styles for run in run_names}
        self.assertEqual(styles, {'M': [TableData.TextStyle.BOLD], 'S': [TableData.TextStyle.UNDERLINE], 'R': []})


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestCalculateMergedAteTimeSyncLock(unittest.TestCase):
    """Locks the 0.1 s association tolerance of the merged and first-stage alignments with jittered timestamps."""

    JITTERED: Tuple[int, ...] = (2, 5, 8)

    def _jittered(self, noise: float, shift: float) -> OdometryData:
        t, positions, quats = _est_arrays('robotA', noise)
        t = t.copy()
        t[list(self.JITTERED)] += shift
        return OdometryData('map', 'robotA', t, positions, quats, CoordinateFrame.NONE)

    def _hand_rmse(self, noise: float) -> float:
        # Only exactly-timed poses associate; the padded first pose (t = 0) repeats the first estimate
        _, est_pos, _ = _est_arrays('robotA', noise)
        padded = np.vstack([est_pos[:1], est_pos])
        keep = [i for i in range(12) if i - 1 not in self.JITTERED]
        gt = _gt_arrays('robotA')[1][keep]
        est = padded[keep]
        rot, trans = _umeyama_se3(est, gt)
        return float(np.sqrt(np.mean(np.linalg.norm(gt - (est @ rot.T + trans), axis=1) ** 2)))

    def test_jitter_beyond_tolerance_drops_poses(self):
        empty = LoopClosureData([], [], [], [], [])
        # 0.15 s merged jitter and 0.3 s first-stage jitter both exceed the 0.1 s tolerance
        slam_data = SLAMData(SimpleNamespace(dataset_version='s'), ['robotA'], [self._jittered(0.05, 0.15)], empty, empty,
                             {"align": {}, "mapping": {}, "offline_rpgo": {}}, 0.0, None,
                             pre_opt_est_trajectories=[self._jittered(0.3, 0.3)])
        result = SLAMEvaluator.calculate_merged_ate(slam_data, _load_gt)
        self.assertEqual(len(result.est_align_list[0].timestamps), 9)
        self.assertEqual([float(ts) for ts in result.gt_align_list[0].timestamps], [0, 1, 2, 4, 5, 7, 8, 10, 11])
        self.assertAlmostEqual(result.merged_metrics.APE.translation_part.rmse, self._hand_rmse(0.05), places=10)
        self.assertAlmostEqual(result.first_stage_metrics.APE.translation_part.rmse, self._hand_rmse(0.3), places=10)


class _SerialPool:
    """Stand-in for multiprocessing.Pool that runs starmap in-process, so the evaluation stays single-process."""

    def __enter__(self) -> '_SerialPool':
        return self

    def __exit__(self, *exc_info) -> None:
        return None

    def starmap(self, fn: Callable, tasks: list) -> list:
        return list(itertools.starmap(fn, tasks))


def _gt_relative(robot_a: str, k_a: int, robot_b: str, k_b: int) -> Tuple[np.ndarray, R]:
    """Ground-truth pose of ``robot_b`` at keyframe ``k_b`` relative to ``robot_a`` at keyframe ``k_a``."""
    _, pos_a, rotations_a = _gt_arrays(robot_a)
    _, pos_b, rotations_b = _gt_arrays(robot_b)
    rot_a = rotations_a[k_a]
    return rot_a.inv().apply(pos_b[k_b] - pos_a[k_a]), rot_a.inv() * rotations_b[k_b]


class _ResultTreeWriter:
    """Writes a small synthetic MeronomyGraph result tree in the layout ``_FakeSystemParams`` resolves."""

    root: Path

    def __init__(self, root: Path):
        self.root = root

    def _method_dir(self, config: str) -> Path:
        return self.root / 'results' / 'seqX' / config

    @staticmethod
    def _lc_edge(robots: List[str], robot_a: str, k_a: int, robot_b: str, k_b: int, trans_offset: List[float],
                 extra_yaw_deg: float) -> str:
        """A ``# LC:`` edge keyed by each robot's letter within the group's sorted ``robots``."""
        t_rel, r_rel = _gt_relative(robot_a, k_a, robot_b, k_b)
        t_rel = t_rel + np.array(trans_offset)
        quat = (r_rel * R.from_euler('z', extra_yaw_deg, degrees=True)).as_quat()
        key_a = ((97 + robots.index(robot_a)) << 56) + k_a
        key_b = ((97 + robots.index(robot_b)) << 56) + k_b
        values = ' '.join(f'{v:.9f}' for v in list(t_rel) + list(quat))
        return f"# LC: synthetic\nEDGE_SE3:QUAT {key_a} {key_b} {values}" + " 1" * 21 + "\n"

    def _write_rpgo(self, rpgo_dir: Path, robots: List[str], noise: float, lc_edges: List[str],
                    inlier_files: Dict[str, List[str]], with_first_stage: bool, runtime: str) -> None:
        (rpgo_dir / 'dense').mkdir(parents=True)
        time_lines: List[str] = []
        vertex_lines: List[str] = []
        for robot_id, robot in enumerate(robots):
            t, positions, quats = _est_arrays(robot, noise)
            rows: List[str] = ["timestamp,x,y,z,qw,qx,qy,qz"]
            for ts, p, q in zip(t, positions, quats):
                rows.append(f"{int(ts * 1e9)},{p[0]:.6f},{p[1]:.6f},{p[2]:.6f},{q[3]:.6f},{q[0]:.6f},{q[1]:.6f},{q[2]:.6f}")
            (rpgo_dir / f'{robot}.csv').write_text('\n'.join(rows) + '\n')
            gt_t = _gt_arrays(robot)[0]
            _, first_pos, first_quats = _est_arrays(robot, 0.3)
            for k, ts in enumerate(gt_t):
                time_lines.append(f"{robot_id} {k} {int(ts * 1e9)} x")
            key_base = (97 + robot_id) << 56
            for k, (p, q) in enumerate(zip(first_pos, first_quats)):
                vertex_lines.append(f"VERTEX_SE3:QUAT {key_base + k} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                                    f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}")
        (rpgo_dir / 'dense' / 'odom_all.time.txt').write_text('\n'.join(time_lines) + '\n')
        (rpgo_dir / 'dense' / 'odom_and_lc.g2o').write_text(''.join(lc_edges))
        for name, edges in inlier_files.items():
            (rpgo_dir / name).write_text(''.join(edges))
        (rpgo_dir / 'runtime.txt').write_text(runtime)
        if with_first_stage:
            (rpgo_dir / 'pre_optimize').mkdir()
            (rpgo_dir / 'pre_optimize' / 'result.g2o').write_text('\n'.join(vertex_lines) + '\n')

    def _write_text(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def write_three_robot_method(self, config: str, noise: float) -> None:
        """One method's results for groups (robotA, robotB, robotC) and (robotB, robotC); the latter has no inter-robot LC."""
        method_dir: Path = self._method_dir(config)
        abc = ['robotA', 'robotB', 'robotC']
        good_ac = self._lc_edge(abc, 'robotA', 3, 'robotC', 4, [0.1, 0.2, -0.1], 2.0)
        far_bc = self._lc_edge(abc, 'robotB', 2, 'robotC', 6, [1.5, 0.0, 0.0], 0.0)
        exact_cc = self._lc_edge(abc, 'robotC', 1, 'robotC', 7, [0.0, 0.0, 0.0], 0.0)
        self._write_rpgo(method_dir / 'rpgo' / 'robotA_robotB_robotC', abc, noise, [good_ac, far_bc, exact_cc],
                         {'inlier_lc_inter_a_b.g2o': [], 'inlier_lc_inter_a_c.g2o': [good_ac], 'inlier_lc_inter_b_c.g2o': [far_bc],
                          'inlier_lc_intra_a.g2o': [], 'inlier_lc_intra_b.g2o': [], 'inlier_lc_intra_c.g2o': [exact_cc]},
                         False, "20.0\n")
        bc = ['robotB', 'robotC']
        exact_bb = self._lc_edge(bc, 'robotB', 0, 'robotB', 4, [0.0, 0.0, 0.0], 0.0)
        rot_cc = self._lc_edge(bc, 'robotC', 1, 'robotC', 7, [0.0, 0.0, 0.0], 9.0)
        self._write_rpgo(method_dir / 'rpgo' / 'robotB_robotC', bc, noise, [exact_bb, rot_cc],
                         {'inlier_lc_inter_a_b.g2o': [], 'inlier_lc_intra_a.g2o': [exact_bb], 'inlier_lc_intra_b.g2o': [rot_cc]},
                         False, "6.0\n")
        for name_a, name_b in itertools.combinations_with_replacement(abc, 2):
            self._write_text(method_dir / 'align' / f'{name_a}_{name_b}' / f'{name_a}_{name_b}.runtime.txt', "Total: 1.0\n")
            if name_a != name_b:
                self._write_text(method_dir / 'align' / f'{name_a}_{name_b}' / 'align.data_size.txt',
                                 "Total submap data size (bytes): 1000000\n")
        for robot in abc:
            self._write_text(method_dir / 'mapping' / robot / f'{robot}.runtime.txt', "Mapping: 5.0\n")

    def write_method(self, config: str, noise: float, inter_offset: float, first_stage: bool, mg_match: bool) -> None:
        """One method's results for groups (robotA, robotB) and (robotA,)."""
        method_dir: Path = self._method_dir(config)
        ab = ['robotA', 'robotB']
        good_inter = self._lc_edge(ab, 'robotA', 3, 'robotB', 2, [0.2, -0.1, 0.05], 1.0)
        far_inter = self._lc_edge(ab, 'robotA', 7, 'robotB', 5, [inter_offset, 0.0, 0.0], 0.0)
        bad_rot_intra = self._lc_edge(ab, 'robotA', 1, 'robotA', 6, [0.1, 0.0, 0.0], 8.0)
        exact_intra = self._lc_edge(ab, 'robotB', 0, 'robotB', 4, [0.0, 0.0, 0.0], 0.0)
        self._write_rpgo(method_dir / 'rpgo' / 'robotA_robotB', ['robotA', 'robotB'], noise,
                         [good_inter, far_inter, bad_rot_intra, exact_intra],
                         {'inlier_lc_inter_a_b.g2o': [good_inter], 'inlier_lc_intra_a.g2o': [bad_rot_intra],
                          'inlier_lc_intra_b.g2o': [exact_intra]}, first_stage, "12.5\n")
        self._write_rpgo(method_dir / 'rpgo' / 'robotA', ['robotA'], noise, [bad_rot_intra],
                         {'inlier_lc_intra_a.g2o': [bad_rot_intra]}, False, "3.0\n")
        align_seconds = {('robotA', 'robotA'): 2.0, ('robotA', 'robotB'): 7.0, ('robotB', 'robotB'): 4.0}
        for (name_a, name_b), seconds in align_seconds.items():
            self._write_text(method_dir / 'align' / f'{name_a}_{name_b}' / f'{name_a}_{name_b}.runtime.txt',
                             f"Total: {seconds + noise}\n")
        self._write_text(method_dir / 'align' / 'robotA_robotB' / 'align.data_size.txt',
                         "Total submap data size (bytes): 2500000\nTotal number of objects sent: 42\n")
        for robot, seconds in (('robotA', 10.0), ('robotB', 20.0)):
            self._write_text(method_dir / 'mapping' / robot / f'{robot}.runtime.txt', f"Mapping: {seconds}\n")
        if mg_match:
            self._write_text(method_dir / 'align' / 'robotA_robotB' / 'align.mg_match.txt',
                             "stage: 0\nstage: 1  n_stage1_matches: 4\nstage: 2  n_stage1_matches: 6  "
                             "n_stage2_child_clipper: 3  n_stage2_unmatched_children_to_parents_clipper: 1  "
                             "n_stage2_unmatched_children_to_children_clipper: 2  stage2_point_error: 0.5000\n")


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestRunEvaluationEndToEndLock(unittest.TestCase):
    """Locks SLAMEvaluator.run_evaluation end to end on a synthetic result tree: loading, written files, and table text.

    Only the MeronomyGraph SystemParams boundary (``SLAMData.load_system_params``), the process pool, and the
    ``latex`` dependency of the clean-style figure are replaced.
    """

    MODES: Tuple[str, ...] = ('ALL', 'ONLY_INTER_LC', 'ONLY_INTRA_LC')

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(plt.close, 'all')
        self.mg_root: Path = Path(self.tmp.name) / 'mg'
        writer = _ResultTreeWriter(self.mg_root)
        writer.write_method('CFG1', 0.05, 2.0, True, False)
        writer.write_method('CFG2', 0.1, 0.3, False, True)
        viz = RobotGroupViz(name_map=None, robot_name_to_color={'robotA': '#FFA501', 'robotB': '#0014FF'},
                            image_path=None, image_x_edge=None, image_extent_offsets=None)
        self.groups = [RobotGroup(('robotB', 'robotA'), 'ds', 'seqX', 'RA-RB', viz), RobotGroup(('robotA',), 'ds', 'seqX', 'RA', viz)]
        self.methods = [SLAMMethod("M1", "Method One", "CFG1", "#AA0000"),
                        SLAMMethod("M2", "Method Two", "CFG2", "#0000AA", {"a.b": 3})]
        self.system_param_calls: List[tuple] = []
        self.visualize_kwargs: List[dict] = []

    def _system_params(self, mg_root: Path, dataset_name: str, dataset_seq: str, method: str,
                       param_overrides: Optional[Dict[str, Any]] = None) -> _FakeSystemParams:
        self.system_param_calls.append((mg_root, dataset_name, dataset_seq, method, param_overrides))
        return _FakeSystemParams(dataset_name, dataset_seq, method, sparsified=False)

    def _run(self, level: FigureOutputLevel, failure_extent_fraction: float = 0.0265) -> Tuple[Path, str]:
        figures_dir: Path = Path(self.tmp.name) / f'figs_{level.name}'
        real_visualize_2D = PathData.visualize_2D
        def visualize_without_latex(*args, **kwargs):
            # The clean style needs a latex binary for Type 1 fonts; everything else is drawn for real
            self.visualize_kwargs.append(dict(kwargs))
            kwargs['only_type1_fonts'] = False
            return real_visualize_2D(*args, **kwargs)
        stdout = io.StringIO()
        with unittest.mock.patch(f'{SLAM_EVALUATOR_MODULE}.Pool', _SerialPool), \
             unittest.mock.patch.object(SLAMData, 'load_system_params', side_effect=self._system_params), \
             unittest.mock.patch.object(SLAMData, 'ensure_MeronomyGraph_importable') as ensure_importable, \
             unittest.mock.patch.object(PathData, 'visualize_2D', side_effect=visualize_without_latex), \
             contextlib.redirect_stdout(stdout):
            SLAMEvaluator.run_evaluation(self.mg_root, Path('out'), self.methods, self.groups, {'use_lidar': False},
                                         figures_dir, _load_gt, failure_extent_fraction=failure_extent_fraction,
                                         figure_output_level=level)
        ensure_importable.assert_called_once_with(self.mg_root)
        return figures_dir / 'out', stdout.getvalue()

    @staticmethod
    def _written_files(base_dir: Path) -> List[str]:
        files: List[str] = []
        for path in base_dir.rglob('*'):
            if path.is_file():
                files.append(str(path.relative_to(base_dir)))
        return sorted(files)

    def _root_files(self) -> List[str]:
        return ['ate_split_table.pdf', 'data_size_table.pdf', 'data_size_table.tex', 'failure_thresholds.pdf',
                'metrics_table.pdf', 'metrics_table_ate.tex', 'mg_match_table.pdf', 'robustness_table.pdf',
                'robustness_table.tex', 'timing_table.pdf', 'timing_table.tex']

    def _expected_every(self) -> List[str]:
        files: List[str] = self._root_files()
        for group in ('RA-RB', 'RA'):
            files.append(f'traj/est_and_gt/all_methods/traj_{group}.pdf')
            files.append(f'traj/est_and_gt/all_methods_clean/traj_{group}.pdf')
            for method in ('M1', 'M2'):
                files.append(f'traj/est_and_gt/individual_methods/traj_{group}_{method}.pdf')
                files.append(f'traj/est_and_gt/individual_methods_and_color_gt/traj_{group}_{method}.pdf')
                files.append(f'traj/gt/traj_{group}_{method}_onlyGT.pdf')
        for mode in self.MODES:
            files.extend([f'{mode}/lc_tables.pdf', f'{mode}/lc_tables.tex'])
            for group in ('RA-RB', 'RA'):
                files.extend([f'{mode}/lc/lc_{group}.pdf', f'{mode}/lc_success_rate/lc_{group}_success_rate.pdf',
                              f'{mode}/lc_with_context/lc_context_{group}.pdf',
                              f'{mode}/lc_side_by_side/lc_side_by_side_{group}.pdf', f'{mode}/lc_sep/lc_sep_{group}.pdf',
                              f'{mode}/lc_sep_inl/lc_sep_inl_{group}.pdf', f'{mode}/traj_lc_comb/traj_lc_comb_{group}.pdf'])
                for method in ('M1', 'M2'):
                    files.append(f'{mode}/traj_lc/traj_lc_{group}_{method}.pdf')
        return sorted(files)

    def _expected_essential(self) -> List[str]:
        files: List[str] = self._root_files()
        for group in ('RA-RB', 'RA'):
            files.append(f'traj/est_and_gt/all_methods/traj_{group}.pdf')
            files.append(f'traj/est_and_gt/all_methods_clean/traj_{group}.pdf')
        for mode in self.MODES:
            files.extend([f'{mode}/lc_tables.pdf', f'{mode}/lc_tables.tex'])
        return sorted(files)

    def test_every_level(self):
        base_dir, stdout = self._run(FigureOutputLevel.EVERY)
        self.assertEqual(self._written_files(base_dir), self._expected_every())
        # Every (group, method) pair is loaded with that method's config and overrides, robots as given
        self.assertEqual([c[3:] for c in self.system_param_calls],
                         [('CFG1', None), ('CFG2', {"a.b": 3}), ('CFG1', None), ('CFG2', {"a.b": 3})])
        self.assertEqual({c[:3] for c in self.system_param_calls}, {(self.mg_root, 'ds', 'seqX')})
        # Only the two all-methods clean figures ask for Type 1 fonts
        self.assertEqual(sum(1 for kw in self.visualize_kwargs if kw.get('only_type1_fonts')), 2)
        self.assertEqual(_stdout_lines(stdout, 'total data generation time'), PINNED['run_eval_time_lines'])
        for rel_path, key in (('metrics_table_ate.tex', 'run_eval_ate_tex'), ('robustness_table.tex', 'run_eval_robust_tex'),
                              ('ALL/lc_tables.tex', 'run_eval_lc_all_tex'),
                              ('ONLY_INTER_LC/lc_tables.tex', 'run_eval_lc_inter_tex'),
                              ('timing_table.tex', 'run_eval_timing_tex'), ('data_size_table.tex', 'run_eval_size_tex')):
            with self.subTest(file=rel_path):
                self.assertEqual(_table_rows((base_dir / rel_path).read_text()), PINNED[key])
        with fitz.open(str(base_dir / 'mg_match_table.pdf')) as doc:
            self.assertEqual(doc.page_count, 6)

    def test_essential_level(self):
        base_dir, _ = self._run(FigureOutputLevel.ESSENTIAL)
        self.assertEqual(self._written_files(base_dir), self._expected_essential())
        # Tables don't depend on the figure level
        self.assertEqual(_table_rows((base_dir / 'metrics_table_ate.tex').read_text()), PINNED['run_eval_ate_tex'])
        self.assertEqual(_table_rows((base_dir / 'ALL' / 'lc_tables.tex').read_text()), PINNED['run_eval_lc_all_tex'])

    def test_three_robots_and_zero_inter_lc_group(self):
        # Second shape: a 3-robot group whose robotC rolls/pitches, and a 2-robot group with only intra-robot LC
        self.mg_root = Path(self.tmp.name) / 'mg3'
        writer = _ResultTreeWriter(self.mg_root)
        writer.write_three_robot_method('CFG3', 0.05)
        writer.write_three_robot_method('CFG4', 0.2)
        viz = self.groups[0].viz_config
        self.groups = [RobotGroup(('robotC', 'robotA', 'robotB'), 'ds', 'seqX', 'RA-RB-RC', viz),
                       RobotGroup(('robotC', 'robotB'), 'ds2', 'seqX', 'RB-RC', viz)]
        self.methods = [SLAMMethod("M3", "Three", "CFG3", "#AA0000"), SLAMMethod("M4", "Four", "CFG4", "#00AA00")]
        base_dir, _ = self._run(FigureOutputLevel.ESSENTIAL, failure_extent_fraction=0.05)
        ate_rows = _table_rows((base_dir / 'metrics_table_ate.tex').read_text())
        self.assertEqual(ate_rows, PINNED['three_ate_tex'])
        # Independent: hand SE3 fit over the CSV-rounded estimates; the zero-inter-LC 2-robot group is suppressed (red ---)
        for row, noise in ((ate_rows[1], 0.05), (ate_rows[2], 0.2)):
            hand_rmse = float(np.sqrt(np.mean(_hand_merged_residuals(['robotA', 'robotB', 'robotC'], noise, 6) ** 2)))
            self.assertIn(f"{hand_rmse:.3f}", row.split('&')[1])
            self.assertIn("\\textcolor[HTML]{CC2222}{---}", row.split('&')[2])
        self.assertEqual(_table_rows((base_dir / 'robustness_table.tex').read_text()), PINNED['three_robust_tex'])
        self.assertEqual(_table_rows((base_dir / 'ALL' / 'lc_tables.tex').read_text()), PINNED['three_lc_all_tex'])
        self.assertEqual(_table_rows((base_dir / 'ONLY_INTER_LC' / 'lc_tables.tex').read_text()), PINNED['three_lc_inter_tex'])
        self.assertEqual(_table_rows((base_dir / 'data_size_table.tex').read_text())[1:3], PINNED['three_size_rows'])

    def test_group_label_collision_raises_before_loading(self):
        viz = self.groups[0].viz_config
        groups = [RobotGroup(('robotA', 'robotB'), 'ds', 's1', 'G', viz), RobotGroup(('robotC',), 'ds', 's2', 'G', viz),
                  RobotGroup(('robotD',), 'ds', 's2', 'H', viz)]
        with unittest.mock.patch(f'{SLAM_EVALUATOR_MODULE}.Pool') as pool, self.assertRaises(ValueError) as ctx:
            SLAMEvaluator.run_evaluation(self.mg_root, Path('out'), self.methods, groups, {}, Path(self.tmp.name),
                                         _load_gt, failure_extent_fraction=0.1)
        self.assertEqual(str(ctx.exception), "group_label collisions for out: {'G': [('robotA', 'robotB'), ('robotC',)]}")
        pool.assert_not_called()


# Golden values captured from the current implementation; the hand-alignment and zero-ATE tests check them independently
PINNED: Dict[str, Any] = {
    'two_merged_ape_t': (0.46027457153688234, 0.24960206476409164, 0.1333081125303266, 0.3867188778285368,
                         0.07224820122934855, 1.550047728910842, 4.660758986476133),
    'two_merged_ape_rot': 3.052057001727363,
    'two_merged_rpe_t': 0.13100522860984234,
    'two_merged_rpe_rot': 1.3644851551564672,
    'two_robot_ape_t': [0.45911667136305956, 0.461660218276839],
    'two_robot_rpe_t': [0.21367934085427306, 0.11178829671157835],
    'two_first_ape_t': 0.5887068616108035,
    'two_first_ape_rot': 6.80360744776399,
    'two_first_rpe_t': 0.7811838056657215,
    'two_est_A5': [7.509590601148067, 1.5363212198445555, 0.4724243698281303],
    'one_rpe_t_5m': 0.21367934085427084,
    'one_rpe_t_1m': 0.07655395052466549,
    'one_ape_t': 0.45223067344746026,
    # run_evaluation end to end; LC counts, data size, and pass/fail cells were checked by hand against the fixture
    'run_eval_time_lines': ['out M1: total data generation time = 58.6s', 'out M2: total data generation time = 58.8s',
                            'out: total data generation time across all runs = 117.4s'],
    'run_eval_ate_tex': ['\\textbf{Method} & \\textbf{RA-RB} & \\textbf{RA} & \\textbf{Average} \\\\',
                         'Method One & \\textbf{0.460} & \\textcolor[HTML]{CC2222}{\\textbf{0.452}} & \\textbf{0.456} \\\\',
                         'Method Two & \\textcolor[HTML]{CC2222}{\\underline{0.477}} & '
                         '\\textcolor[HTML]{CC2222}{\\underline{0.466}} & \\underline{0.471} \\\\'],
    'run_eval_robust_tex': ['\\textbf{Method} & \\textbf{ds} \\\\', '& \\textit{2 groups} \\\\',
                            'Method One & \\textbf{1} \\textbf{(50.0\\%)} \\\\',
                            'Method Two & \\underline{2} \\underline{(100.0\\%)} \\\\'],
    'run_eval_lc_all_tex': ['\\textbf{Method} & \\textbf{RA-RB} & \\textbf{RA} & \\textbf{Average} \\\\',
                            'Method One & \\underline{50.0\\%} & \\textcolor[HTML]{CC2222}{\\textbf{0.0\\%}} & \\underline{25.0\\%} \\\\',
                            'Method Two & \\textbf{75.0\\%} & \\textcolor[HTML]{CC2222}{\\textbf{0.0\\%}} & \\textbf{37.5\\%} \\\\',
                            '\\textbf{Method} & \\textbf{RA-RB} & \\textbf{RA} \\\\',
                            'Method One & \\underline{2}/4 & \\textcolor[HTML]{CC2222}{\\textbf{0}}/1 \\\\',
                            'Method Two & \\textbf{3}/4 & \\textcolor[HTML]{CC2222}{\\textbf{0}}/1 \\\\'],
    'run_eval_lc_inter_tex': ['\\textbf{Method} & \\textbf{RA-RB} & \\textbf{RA} & \\textbf{Average} \\\\',
                              'Method One & \\underline{50.0\\%} & \\textcolor[HTML]{CC2222}{\\textbf{0.0\\%}} & \\underline{25.0\\%} \\\\',
                              'Method Two & \\textbf{100.0\\%} & \\textcolor[HTML]{CC2222}{\\textbf{0.0\\%}} & \\textbf{50.0\\%} \\\\',
                              '\\textbf{Method} & \\textbf{RA-RB} & \\textbf{RA} \\\\',
                              'Method One & \\underline{1}/2 & \\textcolor[HTML]{CC2222}{\\textbf{0}}/\\textcolor[HTML]{CC2222}{0} \\\\',
                              'Method Two & \\textbf{2}/2 & \\textcolor[HTML]{CC2222}{\\textbf{0}}/\\textcolor[HTML]{CC2222}{0} \\\\'],
    'run_eval_timing_tex': ['\\textbf{Method} & \\textbf{RA-RB} & \\textbf{RA} & \\textbf{Average} \\\\',
                            'Method One & \\textbf{13.1} & \\textbf{2.0} & \\textbf{7.6} \\\\',
                            'Method Two & \\underline{13.3} & \\underline{2.1} & \\underline{7.7} \\\\'],
    'run_eval_size_tex': ['\\textbf{Method} & \\textbf{RA-RB} & \\textbf{RA} & \\textbf{Average} \\\\',
                          'Method One & \\textbf{2.50} & \\textbf{0.00} & \\textbf{1.25} \\\\',
                          'Method Two & \\textbf{2.50} & \\textbf{0.00} & \\textbf{1.25} \\\\',
                          '\\textbf{Method} & \\textbf{RA-RB} & \\textbf{RA} & \\textbf{Average} \\\\',
                          'Method One & \\textbf{42} & \\textbf{0} & \\textbf{21} \\\\',
                          'Method Two & \\textbf{42} & \\textbf{0} & \\textbf{21} \\\\'],
    # Second shape; ATE cells are checked independently by hand alignment, LC/data-size cells were worked out by hand
    'three_ate_tex': ['\\textbf{Method} & \\textbf{RA-RB-RC} & \\textbf{RB-RC} & \\textbf{Average} \\\\',
                      'Three & \\textbf{0.380} & \\textcolor[HTML]{CC2222}{---} & \\textbf{0.380} \\\\',
                      'Four & \\underline{0.450} & \\textcolor[HTML]{CC2222}{---} & \\underline{0.450} \\\\'],
    'three_robust_tex': ['\\textbf{Method} & \\textbf{ds} & \\textbf{ds2} \\\\', '& \\textit{1 groups} & \\textit{1 pairs} \\\\',
                         'Three & \\textbf{0} \\textbf{(0.0\\%)} & \\textbf{1} \\textbf{(100.0\\%)} \\\\',
                         'Four & \\textbf{0} \\textbf{(0.0\\%)} & \\textbf{1} \\textbf{(100.0\\%)} \\\\'],
    'three_lc_all_tex': ['\\textbf{Method} & \\textbf{RA-RB-RC} & \\textbf{RB-RC} & \\textbf{Average} \\\\',
                         'Three & \\textbf{66.7\\%} & \\textbf{50.0\\%} & \\textbf{58.3\\%} \\\\',
                         'Four & \\textbf{66.7\\%} & \\textbf{50.0\\%} & \\textbf{58.3\\%} \\\\',
                         '\\textbf{Method} & \\textbf{RA-RB-RC} & \\textbf{RB-RC} \\\\',
                         'Three & \\textbf{2}/3 & \\textbf{1}/2 \\\\', 'Four & \\textbf{2}/3 & \\textbf{1}/2 \\\\'],
    'three_lc_inter_tex': ['\\textbf{Method} & \\textbf{RA-RB-RC} & \\textbf{RB-RC} & \\textbf{Average} \\\\',
                           'Three & \\textbf{50.0\\%} & \\textcolor[HTML]{CC2222}{\\textbf{0.0\\%}} & \\textbf{25.0\\%} \\\\',
                           'Four & \\textbf{50.0\\%} & \\textcolor[HTML]{CC2222}{\\textbf{0.0\\%}} & \\textbf{25.0\\%} \\\\',
                           '\\textbf{Method} & \\textbf{RA-RB-RC} & \\textbf{RB-RC} \\\\',
                           'Three & \\textbf{1}/2 & \\textcolor[HTML]{CC2222}{\\textbf{0}}/\\textcolor[HTML]{CC2222}{0} \\\\',
                           'Four & \\textbf{1}/2 & \\textcolor[HTML]{CC2222}{\\textbf{0}}/\\textcolor[HTML]{CC2222}{0} \\\\'],
    'three_size_rows': ['Three & \\textbf{3.00} & \\textbf{1.00} & \\textbf{2.00} \\\\',
                        'Four & \\textbf{3.00} & \\textbf{1.00} & \\textbf{2.00} \\\\'],
}


if __name__ == '__main__':
    unittest.main()
