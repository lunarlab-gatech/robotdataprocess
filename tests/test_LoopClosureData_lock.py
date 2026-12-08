import matplotlib
matplotlib.use('Agg')

import contextlib
from decimal import Decimal
import io
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path
from robotdataprocess.data_types.Data import CoordinateFrame
from robotdataprocess.data_types.LoopClosureData.LoopClosureData import LoopClosureData
from robotdataprocess.data_types.LoopClosureData.LoopClosureDataResult import LoopClosureDataResult
from robotdataprocess.data_types.PathData import PathData
from robotdataprocess.utils.visualization_utils import darken_color
from scipy.spatial.transform import Rotation as R
import seaborn as sns
import tempfile
from typing import List, Optional, Tuple
import unittest
import unittest.mock

SHOW_PATCH_TARGET = 'robotdataprocess.data_types.LoopClosureData.LoopClosureData.plt.show'


def _make_lc(names: List[Tuple[str, str]], ts_a: List[str], ts_b: List[str],
             trans_err: Optional[List[float]] = None, rot_err: Optional[List[float]] = None,
             thresholds: Optional[Tuple[float, float]] = None) -> LoopClosureData:
    """Builds a LoopClosureData with distinct per-entry transforms and, optionally, preset errors/labels."""
    n: int = len(names)
    translations: List[List[float]] = []
    orientations: List[List[float]] = []
    for i in range(n):
        translations.append([0.1 * (i + 1), -0.2 * (i + 1), 0.3])
        orientations.append([0.0, 0.0, 0.0, 1.0])
    lc = LoopClosureData(np.array([Decimal(t) for t in ts_a], dtype=object),
                         np.array([Decimal(t) for t in ts_b], dtype=object), list(names),
                         np.array(translations, dtype=object).reshape(n, 3),
                         np.array(orientations, dtype=object).reshape(n, 4))
    if trans_err is not None:
        lc.results = LoopClosureDataResult(np.array(trans_err, dtype=np.float64), np.array(rot_err, dtype=np.float64))
        if thresholds is not None:
            lc.label_successful(*thresholds)
    return lc


def _errors_lc(trans_err: List[float], rot_err: List[float],
               thresholds: Tuple[float, float] = (1.0, 5.0)) -> LoopClosureData:
    """LoopClosureData whose only meaningful content is its labelled errors."""
    n: int = len(trans_err)
    names: List[Tuple[str, str]] = [("A", "B")] * n
    stamps: List[str] = [str(i) for i in range(n)]
    return _make_lc(names, stamps, stamps, trans_err, rot_err, thresholds)


def _offsets(collection) -> np.ndarray:
    """Plain float (N, 2) array of a scatter collection's points."""
    return np.asarray(collection.get_offsets(), dtype=float).reshape(-1, 2)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestFromG2oEdgeCasesLock(unittest.TestCase):
    """Locks LoopClosureData.from_g2o's blank-time-line skip and its un-marked non-odometry edge error."""

    A_KEY: int = 97 << 56
    B_KEY: int = 98 << 56

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir: Path = Path(self.tmp.name)
        self.time_path: Path = self.dir / 'time.txt'
        self.time_path.write_text("0 0 1000000000 x\n\n   \n0 2 3500000000 x\n1 7 9250000000 x\n")

    def tearDown(self):
        self.tmp.cleanup()

    def _edge(self, key1: int, key2: int) -> str:
        return f"EDGE_SE3:QUAT {key1} {key2} 1.5 -2.0 0.25 0 0 0.6 0.8" + " 1" * 21

    def test_blank_time_lines_skipped(self):
        g2o_path: Path = self.dir / 'g.g2o'
        g2o_path.write_text("# LC: x\n" + self._edge(self.A_KEY + 2, self.B_KEY + 7) + "\n")
        lc = LoopClosureData.from_g2o(g2o_path, self.time_path)
        self.assertEqual(lc.names, [('a', 'b')])
        self.assertEqual(list(lc.timestamps_a), [Decimal('3.5')])
        self.assertEqual(list(lc.timestamps_b), [Decimal('9.25')])
        np.testing.assert_array_equal(lc.translations.astype(float), [[1.5, -2.0, 0.25]])
        np.testing.assert_array_equal(lc.orientations.astype(float), [[0.0, 0.0, 0.6, 0.8]])

    def test_unmarked_non_odometry_edge_raises(self):
        cases = [("different robots", self.A_KEY + 0, self.B_KEY + 1, "robot 'a' keyframe 0 and robot 'b' keyframe 1"),
                 ("same robot gap of two", self.A_KEY + 0, self.A_KEY + 2, "robot 'a' keyframe 0 and robot 'a' keyframe 2"),
                 ("same keyframe self-edge", self.A_KEY + 0, self.A_KEY + 0, "robot 'a' keyframe 0 and robot 'a' keyframe 0")]
        for name, key1, key2, expected in cases:
            with self.subTest(name):
                g2o_path: Path = self.dir / 'bad.g2o'
                g2o_path.write_text(self._edge(key1, key2) + "\n")
                with self.assertRaises(ValueError) as ctx:
                    LoopClosureData.from_g2o(g2o_path, self.time_path)
                self.assertIn(expected, str(ctx.exception))
                self.assertIn("not marked with '# LC:'", str(ctx.exception))

    def test_lc_marker_reset_by_non_edge_line_but_not_by_comment(self):
        # A comment between the marker and the edge keeps the marker; any other non-edge line clears it
        g2o_path: Path = self.dir / 'marker.g2o'
        g2o_path.write_text("# LC: x\n# note\n" + self._edge(self.A_KEY + 2, self.B_KEY + 7) + "\n")
        lc = LoopClosureData.from_g2o(g2o_path, self.time_path)
        self.assertEqual(lc.names, [('a', 'b')])
        g2o_path.write_text("# LC: x\nVERTEX_SE3:QUAT 1 0 0 0 0 0 0 1\n" + self._edge(self.A_KEY + 2, self.A_KEY + 1) + "\n")
        self.assertEqual(LoopClosureData.from_g2o(g2o_path, self.time_path).num_loop_closures, 0)
        g2o_path.write_text("# LC: x\nVERTEX_SE3:QUAT 1 0 0 0 0 0 0 1\n" + self._edge(self.A_KEY + 2, self.B_KEY + 7) + "\n")
        with self.assertRaises(ValueError):
            LoopClosureData.from_g2o(g2o_path, self.time_path)

    def test_nanosecond_timestamps_exact(self):
        self.time_path.write_text("0 0 1700000000123456789 x\n1 1 1700000000999999999 x\n")
        g2o_path: Path = self.dir / 'ns.g2o'
        g2o_path.write_text("# LC: x\n" + self._edge(self.A_KEY + 0, self.B_KEY + 1) + "\n")
        lc = LoopClosureData.from_g2o(g2o_path, self.time_path)
        self.assertEqual(str(lc.timestamps_a[0]), '1700000000.123456789')
        self.assertEqual(str(lc.timestamps_b[0]), '1700000000.999999999')

    def test_unmarked_consecutive_edge_is_odometry_either_direction(self):
        g2o_path: Path = self.dir / 'odom.g2o'
        g2o_path.write_text(self._edge(self.A_KEY + 2, self.A_KEY + 1) + "\n" + self._edge(self.A_KEY + 0, self.A_KEY + 1) + "\n")
        lc = LoopClosureData.from_g2o(g2o_path, self.time_path)
        self.assertEqual(lc.num_loop_closures, 0)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestPruneByMaskUnlabelledResultsLock(unittest.TestCase):
    """Locks pruning when results exist but label_successful was never called."""

    def test_errors_pruned_and_successful_stays_none(self):
        lc = _make_lc([("A", "A"), ("A", "B"), ("B", "B"), ("B", "A")], ["1", "2", "3", "4"], ["5", "6", "7", "8"],
                      [0.5, 1.5, 2.5, 3.5], [10.0, 20.0, 30.0, 40.0])
        lc.prune_intra_robot_loop_closures()
        np.testing.assert_array_equal(lc.results.translation_errors, [1.5, 3.5])
        np.testing.assert_array_equal(lc.results.rotation_errors, [20.0, 40.0])
        self.assertIsNone(lc.results.successful)
        self.assertEqual(lc.names, [("A", "B"), ("B", "A")])
        self.assertEqual(lc.num_loop_closures, 2)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestMergeEmptyLock(unittest.TestCase):
    """Locks LoopClosureData.merge when nothing (or only empty inputs) is given."""

    def test_no_inputs_and_only_empty_inputs_give_empty(self):
        empty = _make_lc([], [], [])
        for name, inputs in (("no inputs", []), ("only empty", [empty, empty])):
            with self.subTest(name):
                merged = LoopClosureData.merge(inputs)
                self.assertEqual(merged.num_loop_closures, 0)
                self.assertEqual(merged.names, [])
                self.assertEqual(len(merged.timestamps_a), 0)
                self.assertIsNone(merged.results)
                self.assertIsNot(merged, empty)

    def test_empty_inputs_skipped_among_non_empty(self):
        lc = _make_lc([("B", "A")], ["4.5"], ["1.25"])
        merged = LoopClosureData.merge([_make_lc([], [], []), lc])
        self.assertEqual(merged.names, [("B", "A")])
        self.assertEqual(list(merged.timestamps_a), [Decimal("4.5")])
        np.testing.assert_array_equal(merged.translations.astype(float), [[0.1, -0.2, 0.3]])


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestPrintDuplicateInfoTransformsLock(unittest.TestCase):
    """Locks print_duplicate_info's inversion of swapped duplicates before comparing transforms."""

    def _diff_line(self, names: List[Tuple[str, str]], ts_a: List[str], ts_b: List[str], translations: list, quats: list) -> str:
        lc = LoopClosureData(np.array([Decimal(t) for t in ts_a], dtype=object), np.array([Decimal(t) for t in ts_b], dtype=object),
                             names, np.array(translations, dtype=float), np.array(quats, dtype=float))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            lc.print_duplicate_info()
        return buf.getvalue().strip()

    def _inverse(self, t: List[float], quat: List[float]) -> Tuple[List[float], List[float]]:
        rot_inv = R.from_quat(quat).inv()
        return list(rot_inv.apply(-np.array(t))), list(rot_inv.as_quat())

    def test_swapped_inter_robot_duplicate_is_inverted(self):
        t, quat = [1.0, 2.0, 0.0], list(R.from_euler('z', 90, degrees=True).as_quat())
        t_inv, quat_inv = self._inverse(t, quat)
        line = self._diff_line([("A", "B"), ("B", "A")], ["0", "10"], ["10", "0"], [t, t_inv], [quat, quat_inv])
        self.assertEqual(line, "2 total loop closures, 1 duplicates (1 if deduplicated), "
                               "avg duplicate transform diff: 0.0000 m, 0.0000 deg")

    def test_swapped_intra_robot_duplicate_uses_timestamps(self):
        # Same robot on both sides: only the timestamp order says which entry is the swapped one
        t, quat = [0.5, -1.5, 2.0], list(R.from_euler('xz', [30, 60], degrees=True).as_quat())
        t_inv, quat_inv = self._inverse(t, quat)
        line = self._diff_line([("A", "A"), ("A", "A")], ["0", "10"], ["10", "0"], [t, t_inv], [quat, quat_inv])
        self.assertTrue(line.endswith("avg duplicate transform diff: 0.0000 m, 0.0000 deg"), line)

    def test_unswapped_duplicates_compared_directly(self):
        quat = list(R.from_euler('z', 90, degrees=True).as_quat())
        line = self._diff_line([("A", "B"), ("A", "B")], ["0", "0"], ["10", "10"], [[1.0, 2.0, 0.0], [1.0, 2.0, 3.0]],
                               [quat, [0.0, 0.0, 0.0, 1.0]])
        self.assertTrue(line.endswith("avg duplicate transform diff: 3.0000 m, 90.0000 deg"), line)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestCalculateErrorsNonCommutingLock(unittest.TestCase):
    """Locks calculate_errors' relative GT transform (A^-1 * B) with rotations that don't commute."""

    def _path(self, quat: np.ndarray, position: List[float]) -> PathData:
        return PathData('map', np.array([0.0, 10.0]), np.array([position, position], dtype=float),
                        np.array([quat, quat], dtype=float), CoordinateFrame.NONE)

    def test_relative_rotation_order(self):
        rot_a = R.from_euler('x', 90, degrees=True)
        rot_b = R.from_euler('z', 90, degrees=True)
        paths = {"A": self._path(rot_a.as_quat(), [1.0, 2.0, 3.0]), "B": self._path(rot_b.as_quat(), [4.0, 0.0, -1.0])}
        rel_rot = rot_a.inv() * rot_b
        rel_t = rot_a.inv().apply(np.array([3.0, -2.0, -4.0]))
        lc = LoopClosureData(np.array([Decimal(5), Decimal(5)], dtype=object), np.array([Decimal(5), Decimal(5)], dtype=object),
                             [("A", "B"), ("A", "B")], np.array([rel_t, [0.0, 0.0, 0.0]]),
                             np.array([rel_rot.as_quat(), [0.0, 0.0, 0.0, 1.0]]))
        lc.calculate_errors(paths)
        # Exact GT transform -> zero error; identity estimate -> the full 120 deg / |rel_t| error
        self.assertLess(lc.results.translation_errors[0], 1e-12)
        self.assertLess(lc.results.rotation_errors[0], 1e-6)
        self.assertAlmostEqual(lc.results.translation_errors[1], np.sqrt(29.0), places=12)
        self.assertAlmostEqual(lc.results.rotation_errors[1], 120.0, places=9)
        np.testing.assert_allclose(rel_t, [3.0, -4.0, 2.0], atol=1e-12)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestLabelSuccessfulBoundaryLock(unittest.TestCase):
    """Locks that errors exactly at either threshold count as successful."""

    def test_equality_is_successful_per_axis(self):
        lc = _errors_lc([1.0, 0.5, 1.0, 1.0000001, 0.2], [2.0, 5.0, 5.0, 1.0, 5.0000001])
        np.testing.assert_array_equal(lc.results.successful, [True, True, True, False, False])


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestPrintSuccessfulLcDiffLock(unittest.TestCase):
    """Locks every message and error of LoopClosureData.print_successful_lc_diff."""

    def _self_lc(self) -> LoopClosureData:
        # Successful: 0, 1, 2, 4, 5; entry 3 is over the threshold and must be skipped
        return _make_lc([("A", "B"), ("A", "B"), ("A", "C"), ("A", "B"), ("B", "C"), ("A", "B")],
                        ["1", "3", "5", "7", "9", "11"], ["2", "4", "6", "8", "10", "12"],
                        [0.1, 0.2, 0.3, 9.0, 0.4, 0.5], [1.0, 2.0, 3.0, 9.0, 4.0, 0.5], (1.0, 5.0))

    def _other_lc(self) -> LoopClosureData:
        # Entry 1 is stored swapped; trans/rot exactly at a threshold must not be listed as a reason
        return _make_lc([("A", "B"), ("B", "A"), ("A", "B"), ("B", "C"), ("A", "B")],
                        ["1", "4", "7", "9", "11"], ["2", "3", "8", "10", "12"],
                        [0.7, 1.5, 0.0, 1.0, 2.25], [0.3, 5.0, 0.0, 6.0, 7.5], (1.0, 5.0))

    def _run(self, self_lc: LoopClosureData, other_lc: LoopClosureData, **kwargs) -> List[str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self_lc.print_successful_lc_diff(other_lc, **kwargs)
        return buf.getvalue().splitlines()

    def test_all_message_kinds(self):
        lines = self._run(self._self_lc(), self._other_lc(), self_label="S", other_label="O")
        self.assertEqual(lines, [
            "A@1 <-> B@2: successful in both S and O",
            "A@3 <-> B@4: successful in S, found in O but not successful (trans err 1.500m > 1.0m) "
            "(S trans err 0.200m, rot err 2.000deg; O trans err 1.500m, rot err 5.000deg)",
            "A@5 <-> C@6: successful in S, no corresponding LC found in O",
            "B@9 <-> C@10: successful in S, found in O but not successful (rot err 6.000deg > 5.0deg) "
            "(S trans err 0.400m, rot err 4.000deg; O trans err 1.000m, rot err 6.000deg)",
            "A@11 <-> B@12: successful in S, found in O but not successful (trans err 2.250m > 1.0m, rot err 7.500deg > 5.0deg) "
            "(S trans err 0.500m, rot err 0.500deg; O trans err 2.250m, rot err 7.500deg)",
        ])

    def test_default_labels(self):
        lines = self._run(self._self_lc(), self._other_lc())
        self.assertEqual(lines[0], "A@1 <-> B@2: successful in both self and other")

    def test_no_successful_prints_nothing(self):
        self_lc = _make_lc([("A", "B")], ["1"], ["2"], [3.0], [1.0], (1.0, 5.0))
        self.assertEqual(self._run(self_lc, self._other_lc()), [])

    def test_unlabelled_inputs_raise(self):
        labelled = self._self_lc()
        no_results = _make_lc([("A", "B")], ["1"], ["2"])
        unlabelled = _make_lc([("A", "B")], ["1"], ["2"], [0.1], [0.1])
        for name, self_lc, other_lc, expected in (
                ("self no results", no_results, labelled, "S: self.results.successful is None"),
                ("self unlabelled", unlabelled, labelled, "S: self.results.successful is None"),
                ("other no results", labelled, no_results, "O: other.results.successful is None"),
                ("other unlabelled", labelled, unlabelled, "O: other.results.successful is None")):
            with self.subTest(name), self.assertRaises(ValueError) as ctx:
                self_lc.print_successful_lc_diff(other_lc, "S", "O")
            self.assertTrue(str(ctx.exception).startswith(expected), str(ctx.exception))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestVisualizeSuccessRateLock(unittest.TestCase):
    """Locks the plotted data, layout, and argument checks of LoopClosureData.visualize_success_rate."""

    def setUp(self):
        # Errors land exactly on the threshold grid so the "<=" comparison is observable
        self.lc = _errors_lc([0.0, 1.0, 2.0, 4.0], [5.0, 10.0, 20.0, 40.0])
        self.empty = _errors_lc([], [])

    def tearDown(self):
        plt.close('all')

    def test_rate_and_count_plots(self):
        fig = LoopClosureData.visualize_success_rate([self.lc, self.empty], ["L", "E"], num_thresholds=5, show_plots=False)
        axes = fig.axes
        self.assertEqual(len(axes), 8)
        ax1, ax2, ax3, ax4, ax5, ax6, ax5_top, ax6_top = axes
        np.testing.assert_array_equal(ax3.lines[0].get_xdata(), [0.0, 1.0, 2.0, 3.0, 4.0])
        np.testing.assert_array_equal(ax3.lines[0].get_ydata(), [1, 2, 3, 3, 4])
        np.testing.assert_array_equal(ax4.lines[0].get_xdata(), [0.0, 10.0, 20.0, 30.0, 40.0])
        np.testing.assert_array_equal(ax4.lines[0].get_ydata(), [0, 2, 3, 3, 4])
        np.testing.assert_array_equal(ax1.lines[0].get_ydata(), [25.0, 50.0, 75.0, 75.0, 100.0])
        np.testing.assert_array_equal(ax2.lines[0].get_ydata(), [0.0, 50.0, 75.0, 75.0, 100.0])
        np.testing.assert_array_equal(ax6.lines[0].get_ydata(), [0.0, 1.0, 2.0, 2.0, 3.0])
        np.testing.assert_array_equal(ax5.lines[0].get_ydata(), [0.0, 25.0, 50.0, 50.0, 75.0])
        for ax in (ax1, ax2, ax5):
            np.testing.assert_array_equal(ax.lines[1].get_ydata(), np.zeros(5))
        for ax in (ax3, ax4, ax6):
            np.testing.assert_array_equal(ax.lines[1].get_ydata(), np.zeros(5))
        self.assertEqual(ax1.get_xlim(), (0.0, 4.0))
        self.assertEqual(ax2.get_xlim(), (0.0, 40.0))
        self.assertEqual(ax1.get_ylim(), (0.0, 105.0))
        self.assertEqual(ax5_top.get_xlim(), (0.0, 20.0))
        self.assertEqual(ax6_top.get_xlim(), (0.0, 20.0))
        self.assertEqual(ax5.get_title(), "Loop Closure Success Rate vs Combined Thresholds (1 m = 5°)")
        self.assertEqual(ax6_top.get_xlabel(), "Rotation Threshold (degrees)")
        self.assertEqual([t.get_text() for t in ax3.get_legend().get_texts()], ["L", "E"])
        self.assertEqual(ax3.get_legend().get_title().get_text(), "Run")

    def test_count_only_layout_and_fractions(self):
        fig = LoopClosureData.visualize_success_rate([self.lc], ["L"], num_thresholds=3, show_plots=False,
                                                     max_translation_frac=0.5, max_rotation_frac=1.0,
                                                     include_rate_plots=False)
        self.assertEqual(len(fig.axes), 4)
        ax3, ax4, ax6, ax6_top = fig.axes
        np.testing.assert_array_equal(ax3.lines[0].get_xdata(), [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(ax3.lines[0].get_ydata(), [1, 2, 3])
        np.testing.assert_array_equal(ax4.lines[0].get_xdata(), [0.0, 20.0, 40.0])
        np.testing.assert_array_equal(ax4.lines[0].get_ydata(), [0, 3, 4])
        np.testing.assert_array_equal(ax6.lines[0].get_ydata(), [0.0, 1.0, 2.0])
        self.assertEqual(ax3.get_title(), "Loop Closures Under Translation Threshold")
        self.assertEqual(ax6_top.get_xlim(), (0.0, 10.0))
        self.assertEqual(fig.get_size_inches().tolist(), [30.0, 9.0])

    def test_all_empty_uses_unit_range(self):
        fig = LoopClosureData.visualize_success_rate([self.empty], ["E"], num_thresholds=3, show_plots=False)
        np.testing.assert_array_equal(fig.axes[2].lines[0].get_xdata(), [0.0, 0.5, 1.0])
        np.testing.assert_array_equal(fig.axes[3].lines[0].get_xdata(), [0.0, 0.5, 1.0])

    def test_show_plots_calls_show(self):
        with unittest.mock.patch(SHOW_PATCH_TARGET) as show:
            LoopClosureData.visualize_success_rate([self.lc], ["L"], num_thresholds=3)
        show.assert_called_once_with()

    def test_invalid_arguments_raise(self):
        cases = [({'labels': ["L", "M"]}, "labels must have the same length as lc_data_list"),
                 ({'max_translation_frac': 0.0}, "max_translation_frac must be in (0, 1]"),
                 ({'max_translation_frac': 1.0001}, "max_translation_frac must be in (0, 1]"),
                 ({'max_rotation_frac': 0.0}, "max_rotation_frac must be in (0, 1]"),
                 ({'max_rotation_frac': 1.5}, "max_rotation_frac must be in (0, 1]")]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError) as ctx:
                call_kwargs = {'labels': ["L"], 'show_plots': False}
                call_kwargs.update(kwargs)
                LoopClosureData.visualize_success_rate([self.lc], **call_kwargs)
            self.assertEqual(str(ctx.exception), message)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestVisualizeErrorScatterLock(unittest.TestCase):
    """Locks the plotted points, colors, limits, legend, ticks, stats, and checks of visualize_error_scatter."""

    def setUp(self):
        # Successful (<= 1 m and <= 5 deg): entries 0 and 2 only; entry 1 is exactly at the trans threshold but over rot
        self.lc = _errors_lc([0.5, 1.0, 0.05, 30.0], [1.0, 8.0, 0.2, 90.0])
        self.lc_b = _errors_lc([0.2, 4.0, 0.08], [3.0, 0.5, 2.0])

    def tearDown(self):
        plt.close('all')

    def _scatter(self, lc_list: List[LoopClosureData], labels: List[str], **kwargs):
        """Runs the scatter into a caller-owned axes so the figure stays open for inspection."""
        fig, ax = plt.subplots()
        returned_fig, stats = LoopClosureData.visualize_error_scatter(lc_list, labels, show_plots=False, ax=ax, **kwargs)
        self.assertIs(returned_fig, fig)
        return ax, stats

    def test_plain_entries_points_limits_stats(self):
        ax, stats = self._scatter([self.lc, self.lc_b], ["L", "B"])
        palette = sns.color_palette("bright", 2)
        self.assertEqual(len(ax.collections), 2)
        np.testing.assert_array_equal(_offsets(ax.collections[0]), [[0.5, 1.0], [1.0, 8.0], [0.05, 0.2], [30.0, 90.0]])
        np.testing.assert_array_equal(_offsets(ax.collections[1]), [[0.2, 3.0], [4.0, 0.5], [0.08, 2.0]])
        np.testing.assert_array_equal(ax.collections[0].get_sizes(), [75])
        np.testing.assert_array_almost_equal(ax.collections[0].get_facecolor()[0], to_rgba(palette[0], 0.8))
        np.testing.assert_array_almost_equal(ax.collections[1].get_facecolor()[0], to_rgba(palette[1], 0.8))
        self.assertEqual(ax.get_xlim(), (0.05 * 0.95, 30.0 * 1.05))
        self.assertEqual(ax.get_ylim(), (0.2 * 0.95, 90.0 * 1.05))
        self.assertEqual(ax.get_xscale(), 'log')
        self.assertEqual(ax.get_xlabel(), "Translation Error (m)")
        self.assertEqual(ax.get_ylabel(), "Rotation Error (degrees)")
        self.assertEqual(stats, [
            {"label": "L", "success_rate": 50.0, "num_successful_loop_closures": 2, "num_loop_closures": 4},
            {"label": "B", "success_rate": 2 / 3 * 100, "num_successful_loop_closures": 2, "num_loop_closures": 3},
        ])
        legend = ax.get_legend()
        self.assertEqual([t.get_text() for t in legend.get_texts()], ["L", "B"])
        self.assertEqual(legend.get_title().get_text(), "Run")
        rects = [p for p in ax.patches if isinstance(p, Rectangle) and p.get_xy() == (1e-6, 1e-6)]
        self.assertEqual(len(rects), 1)
        self.assertEqual((rects[0].get_width(), rects[0].get_height()), (1.0, 5.0))
        self.assertEqual(ax.get_title(), "")

    def test_fraction_limits_hide_points(self):
        ax, _ = self._scatter([self.lc], ["L"], max_translation_frac=0.5, max_rotation_frac=0.1, title="T")
        # Trans kept <= 15 -> max 1.0; rot kept <= 9 -> max 8.0; the 30 m / 90 deg point is not drawn
        self.assertEqual(ax.get_xlim(), (0.05 * 0.95, 1.0 * 1.05))
        self.assertEqual(ax.get_ylim(), (0.2 * 0.95, 8.0 * 1.05))
        np.testing.assert_array_equal(_offsets(ax.collections[0]), [[0.5, 1.0], [1.0, 8.0], [0.05, 0.2]])
        self.assertEqual(ax.get_title(), "T")

    def test_zero_error_clamped_and_empty_fallback(self):
        ax, _ = self._scatter([_errors_lc([0.0, 2.0], [0.0, 4.0])], ["Z"])
        self.assertEqual(ax.get_xlim(), (1e-6, 2.0 * 1.05))
        self.assertEqual(ax.get_ylim(), (1e-6, 4.0 * 1.05))
        ax_empty, stats = self._scatter([_errors_lc([], [])], ["E"])
        self.assertEqual(ax_empty.get_xlim(), (1e-6, 1.0))
        self.assertEqual(ax_empty.get_ylim(), (1e-6, 1.0))
        self.assertEqual(stats, [{"label": "E", "success_rate": 0, "num_successful_loop_closures": 0, "num_loop_closures": 0}])

    def test_inlier_masks(self):
        mask = np.array([True, False, False, True])
        ax, _ = self._scatter([self.lc, self.lc_b], ["L", "B"], inlier_masks=[mask, None], marker_size_x=10, marker_size_star=20)
        palette = sns.color_palette("bright", 2)
        # L: outliers, then its inlier stars; B (no mask): outliers only
        self.assertEqual(len(ax.collections), 3)
        np.testing.assert_array_equal(_offsets(ax.collections[0]), [[1.0, 8.0], [0.05, 0.2]])
        np.testing.assert_array_equal(_offsets(ax.collections[1]), [[0.5, 1.0], [30.0, 90.0]])
        np.testing.assert_array_equal(_offsets(ax.collections[2]), [[0.2, 3.0], [4.0, 0.5], [0.08, 2.0]])
        np.testing.assert_array_equal(ax.collections[0].get_sizes(), [10])
        np.testing.assert_array_equal(ax.collections[1].get_sizes(), [20])
        np.testing.assert_array_almost_equal(ax.collections[1].get_facecolor()[0], to_rgba(darken_color(palette[0]), 0.8))
        self.assertEqual([t.get_text() for t in ax.get_legend().get_texts()], ["L", "B"])

    def test_group_indices_share_colors_and_legend(self):
        lc_c = _errors_lc([0.3], [0.3])
        lc_d = _errors_lc([2.0, 3.0], [6.0, 7.0])
        ax, stats = self._scatter([self.lc, self.lc_b, lc_c, lc_d], ["L", "B", "L [Inliers]", "B [Inliers]"],
                                  group_indices=[5, 2, 5, 2])
        palette = sns.color_palette("bright", 2)
        # Entries 0/1 draw every point as X; entries 2/3 draw an empty X set, then all their points as stars
        self.assertEqual([len(_offsets(c)) for c in ax.collections], [4, 3, 0, 1, 0, 2])
        np.testing.assert_array_equal(_offsets(ax.collections[3]), [[0.3, 0.3]])
        np.testing.assert_array_equal(ax.collections[5].get_sizes(), [300])
        np.testing.assert_array_almost_equal(ax.collections[3].get_facecolor()[0], to_rgba(darken_color(palette[0]), 0.8))
        np.testing.assert_array_almost_equal(ax.collections[5].get_facecolor()[0], to_rgba(darken_color(palette[1]), 0.8))
        legend = ax.get_legend()
        self.assertEqual([t.get_text() for t in legend.get_texts()], ["L", "B", "All loop closures", "Inliers"])
        handles = legend.legend_handles if hasattr(legend, 'legend_handles') else legend.legendHandles
        self.assertIsInstance(handles[0], Patch)
        self.assertIsInstance(handles[2], Line2D)
        np.testing.assert_array_almost_equal(handles[0].get_facecolor(), to_rgba(palette[0]))
        np.testing.assert_array_almost_equal(handles[1].get_facecolor(), to_rgba(palette[1]))
        self.assertEqual([s["num_loop_closures"] for s in stats], [4, 3, 1, 2])

    def test_explicit_colors_override_palette(self):
        ax, _ = self._scatter([self.lc, self.lc_b], ["L", "B"], colors=["#112233", "#AA5500"])
        np.testing.assert_array_almost_equal(ax.collections[0].get_facecolor()[0], to_rgba("#112233", 0.8))
        np.testing.assert_array_almost_equal(ax.collections[1].get_facecolor()[0], to_rgba("#AA5500", 0.8))

    def test_color_by_values(self):
        values = [np.array([10.0, 20.0, 30.0, 40.0])]
        mask = np.array([False, False, True, False])
        ax, _ = self._scatter([self.lc], ["L"], inlier_masks=[mask], color_by_values=values, color_by_label="Score")
        viridis = plt.get_cmap("viridis")
        np.testing.assert_array_almost_equal(ax.collections[0].get_facecolor()[:, :3],
                                             viridis(np.array([0.0, 1 / 3, 1.0]))[:, :3])
        np.testing.assert_array_almost_equal(ax.collections[1].get_facecolor()[:, :3], viridis(np.array([2 / 3]))[:, :3])
        self.assertIsNone(ax.get_legend())
        self.assertEqual(ax.get_figure().axes[-1].get_ylabel(), "Score")
        ax_default, _ = self._scatter([self.lc], ["L"], color_by_values=values)
        self.assertEqual(ax_default.get_figure().axes[-1].get_ylabel(), "Value")

    def test_tick_labels_and_gridlines(self):
        ax, _ = self._scatter([self.lc], ["L"])
        visible_by_loc = {}
        grid_by_loc = {}
        for tick in ax.xaxis.get_major_ticks():
            loc = round(float(tick.get_loc()), 9)
            visible_by_loc[loc] = tick.label1.get_visible()
            grid_by_loc[loc] = (tick.gridline.get_color(), tick.gridline.get_alpha(), tick.gridline.get_linewidth())
        expected_visible = {0.1: True, 0.2: True, 0.3: False, 0.5: False, 1.0: True, 2.0: True, 3.0: False, 4.0: True,
                            9.0: False, 10.0: True}
        for loc, visible in expected_visible.items():
            self.assertEqual(visible_by_loc[loc], visible, loc)
        self.assertEqual(grid_by_loc[1.0], ('#666666', 0.8, 2.5))
        self.assertEqual(grid_by_loc[2.0], ("#CCCCCCD8", 0.5, 2.5))
        self.assertEqual(ax.get_xticklabels()[0].get_rotation(), 90.0)

    def test_owned_figure_show_and_save(self):
        with unittest.mock.patch(SHOW_PATCH_TARGET) as show:
            fig, stats = LoopClosureData.visualize_error_scatter([self.lc], ["L"])
        show.assert_called_once_with()
        self.assertEqual(fig.get_size_inches().tolist(), [10.0, 10.0])
        self.assertEqual(stats[0]["num_successful_loop_closures"], 2)
        self.assertFalse(plt.fignum_exists(fig.number))
        with tempfile.TemporaryDirectory() as tmp_dir:
            save_path: Path = Path(tmp_dir) / 'scatter.png'
            with unittest.mock.patch(SHOW_PATCH_TARGET) as show:
                LoopClosureData.visualize_error_scatter([self.lc], ["L"], show_plots=False, save_path=str(save_path))
            show.assert_not_called()
            self.assertGreater(save_path.stat().st_size, 0)
        with unittest.mock.patch(SHOW_PATCH_TARGET) as show:
            fig, _ = LoopClosureData.visualize_error_scatter([self.lc], ["L"], show_plots=False)
        show.assert_not_called()
        self.assertFalse(plt.fignum_exists(fig.number))
        with self.assertRaises(RuntimeError) as ctx:
            LoopClosureData.visualize_error_scatter([self.lc], ["L"], show_plots=True, save_path="unused.png")
        self.assertEqual(str(ctx.exception), "Can't enable both show_plots and save_path!")

    def test_invalid_arguments_raise(self):
        mismatched = _errors_lc([0.1], [0.1], thresholds=(2.0, 5.0))
        _, ax = plt.subplots()
        lcs = [self.lc, self.lc_b]
        cases = [
            ({'inlier_masks': [None, None], 'group_indices': [0, 0]}, "inlier_masks and group_indices are mutually exclusive"),
            ({'ax': ax, 'show_plots': True}, "ax is mutually exclusive with show_plots and save_path"),
            ({'ax': ax, 'show_plots': False, 'save_path': 'x.png'}, "ax is mutually exclusive with show_plots and save_path"),
            ({'labels': ["L"]}, "labels must have the same length as lc_data_list"),
            ({'inlier_masks': [None]}, "inlier_masks must have the same length as lc_data_list"),
            ({'group_indices': [0]}, "group_indices must have the same length as lc_data_list"),
            ({'colors': ["#000000"]}, "colors must have the same length as lc_data_list"),
            ({'color_by_values': [np.zeros(4)]}, "color_by_values must have the same length as lc_data_list"),
            ({'max_translation_frac': 0.0}, "max_translation_frac must be in (0, 1]"),
            ({'max_translation_frac': 1.01}, "max_translation_frac must be in (0, 1]"),
            ({'max_rotation_frac': -1.0}, "max_rotation_frac must be in (0, 1]"),
            ({'max_rotation_frac': 2.0}, "max_rotation_frac must be in (0, 1]"),
        ]
        for kwargs, message in cases:
            call_kwargs = {'labels': ["L", "B"], 'show_plots': False}
            call_kwargs.update(kwargs)
            with self.subTest(message=message, keys=sorted(kwargs)), self.assertRaises(ValueError) as ctx:
                LoopClosureData.visualize_error_scatter(lcs, **call_kwargs)
            self.assertTrue(str(ctx.exception).startswith(message), str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            LoopClosureData.visualize_error_scatter([self.lc] * 3, ["a", "b", "c"], group_indices=[4, 4, 4], show_plots=False)
        self.assertEqual(str(ctx.exception), "Each group index may appear at most twice; found >2 occurrences for: [4]")
        with self.assertRaises(ValueError) as ctx:
            LoopClosureData.visualize_error_scatter([self.lc, mismatched, self.lc_b], ["a", "b", "c"], show_plots=False)
        self.assertIn("entries at indices [1] don't match entry 0's (1.0, 5.0)", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
