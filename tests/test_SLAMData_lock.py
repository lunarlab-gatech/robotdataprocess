import contextlib
from decimal import Decimal
import io
import math
import numpy as np
import os
from pathlib import Path
from robotdataprocess.data_types.LoopClosureData.LoopClosureData import LoopClosureData
from robotdataprocess.data_types.LoopClosureData.LoopClosureDataResult import LoopClosureFilterMode
from robotdataprocess.data_types.SLAMData import SLAMData
import tempfile
from test_SLAMData import _FakeSystemParams
from typing import Dict, List, Optional, Tuple
import unittest
from unittest.mock import MagicMock, patch

A_KEY: int = 97 << 56
B_KEY: int = 98 << 56


def _lc_edge(key_a: int, key_b: int, tx: float) -> str:
    """One ``# LC:``-marked g2o edge with translation ``(tx, 0, 0)`` and identity rotation."""
    return f"# LC: x\nEDGE_SE3:QUAT {key_a} {key_b} {tx} 0 0 0 0 0 1" + " 1" * 21 + "\n"


def _lc_from_names(names: List[Tuple[str, str]]) -> LoopClosureData:
    """LoopClosureData with one entry per name pair and distinct timestamps."""
    n: int = len(names)
    stamps = np.array([Decimal(i) for i in range(n)], dtype=object)
    return LoopClosureData(stamps, stamps + 100, list(names), np.arange(3 * n, dtype=float).reshape(n, 3),
                           np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestLoadMgMatchStatsLock(unittest.TestCase):
    """Locks SLAMData.load_mg_match_stats: per-pair file discovery, stage tallies, and per-stage field collection."""

    STAGE2_FULL: str = ("stage: 2  n_stage1_matches: 7  n_kids1: 3  n_kids2: 4  n_stage2_parent_clipper: 2"
                        "  n_stage2_child_clipper: 5  n_stage2_unmatched_children_to_parents_clipper: 1"
                        "  n_stage2_unmatched_children_to_children_clipper: 6  n_stage2_final_matches: 9"
                        "  stage2_point_error: 0.1250")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mg_root: Path = Path(self.tmp.name)
        self.params = _FakeSystemParams(dataset_name='ds', dataset_version='seq', method='MG', sparsified=False)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name_a: str, name_b: str, text: str) -> None:
        align_dir: Path = self.params.align_result_dir(self.mg_root / 'results', name_a, name_b, {})
        align_dir.mkdir(parents=True, exist_ok=True)
        (align_dir / 'align.mg_match.txt').write_text(text)

    def _load(self, robot_names: list) -> Optional[Dict]:
        return SLAMData.load_mg_match_stats(self.mg_root, self.params, robot_names, {})

    def test_no_files_returns_none(self):
        self.assertIsNone(self._load(['a', 'b']))

    def test_tallies_and_fields_across_pairs(self):
        # Intra (a, a) and inter (a, b) files exist; (b, b) has none and is skipped
        self._write('a', 'a', "stage: 0\n\n   \nstage: 1  n_stage1_matches: 4\n")
        self._write('a', 'b', "stage: 1  n_stage1_matches: 11\n" + self.STAGE2_FULL + "\n"
                    + "stage: 2  n_stage1_matches: 2  n_stage2_child_clipper: 8  stage2_point_error: nan\n"
                    + "stage: 0\nstage: 2\n")
        stats = self._load(['a', 'b'])
        self.assertEqual(stats["stage_counts"], {0: 2, 1: 2, 2: 3})
        self.assertEqual(stats["n_stage1_matches"], [4, 11, 7, 2])
        self.assertEqual(stats["n_stage2_child_clipper"], [5, 8])
        self.assertEqual(stats["n_stage2_unmatched_children_to_parents_clipper"], [1])
        self.assertEqual(stats["n_stage2_unmatched_children_to_children_clipper"], [6])
        self.assertEqual(stats["stage2_point_error"][0], 0.125)
        self.assertTrue(math.isnan(stats["stage2_point_error"][1]))
        self.assertEqual(len(stats["stage2_point_error"]), 2)
        self.assertEqual(sorted(stats.keys()), sorted([
            "stage_counts", "n_stage1_matches", "n_stage2_child_clipper",
            "n_stage2_unmatched_children_to_parents_clipper", "n_stage2_unmatched_children_to_children_clipper",
            "stage2_point_error"]))
        for field in ("n_stage1_matches", "n_stage2_child_clipper"):
            self.assertTrue(all(isinstance(v, int) for v in stats[field]), field)

    def test_stage1_ignores_stage2_fields(self):
        self._write('a', 'a', "stage: 1  n_stage1_matches: 3  n_stage2_child_clipper: 99  stage2_point_error: 4.0\n")
        stats = self._load(['a'])
        self.assertEqual(stats["stage_counts"], {0: 0, 1: 1, 2: 0})
        self.assertEqual(stats["n_stage1_matches"], [3])
        self.assertEqual(stats["n_stage2_child_clipper"], [])
        self.assertEqual(stats["stage2_point_error"], [])

    def test_empty_file_counts_as_found(self):
        self._write('b', 'c', "")
        stats = self._load(['a', 'b', 'c'])
        self.assertEqual(stats["stage_counts"], {0: 0, 1: 0, 2: 0})
        self.assertEqual(stats["n_stage1_matches"], [])

    def test_pairs_read_in_combination_order(self):
        self._write('b', 'c', "stage: 1  n_stage1_matches: 30\n")
        self._write('a', 'c', "stage: 1  n_stage1_matches: 20\n")
        self._write('a', 'b', "stage: 1  n_stage1_matches: 10\n")
        self._write('c', 'c', "stage: 1  n_stage1_matches: 40\n")
        self.assertEqual(self._load(['a', 'b', 'c'])["n_stage1_matches"], [10, 20, 30, 40])

    def test_unsorted_robot_names_raise(self):
        with self.assertRaises(ValueError) as ctx:
            self._load(['b', 'a'])
        self.assertEqual(str(ctx.exception), "robot_names must be sorted, got ['b', 'a']")


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestLoadLcDataInlierDedupLock(unittest.TestCase):
    """Locks that load_LC_data deduplicates the merged inlier set, including swapped duplicates."""

    def test_inlier_duplicates_pruned(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            mg_root: Path = Path(tmp_dir)
            params = _FakeSystemParams('ds', 'seq', 'M', sparsified=False)
            rpgo_dir: Path = params.rpgo_result_dir(mg_root / 'results', ['a', 'b'], {})
            (rpgo_dir / 'dense').mkdir(parents=True)
            (rpgo_dir / 'dense' / 'odom_all.time.txt').write_text("0 0 0\n0 1 1000000000\n1 0 500000000\n1 1 2500000000\n")
            (rpgo_dir / 'dense' / 'odom_and_lc.g2o').write_text(_lc_edge(A_KEY + 0, B_KEY + 1, 1.0))
            (rpgo_dir / 'inlier_lc_inter_a_b.g2o').write_text(
                _lc_edge(A_KEY + 0, B_KEY + 1, 1.0) + _lc_edge(A_KEY + 0, B_KEY + 1, 2.0) + _lc_edge(B_KEY + 1, A_KEY + 0, 3.0)
                + _lc_edge(A_KEY + 1, B_KEY + 0, 4.0))
            (rpgo_dir / 'inlier_lc_intra_a.g2o').write_text(_lc_edge(A_KEY + 0, A_KEY + 1, 5.0) + _lc_edge(A_KEY + 1, A_KEY + 0, 6.0))
            (rpgo_dir / 'inlier_lc_intra_b.g2o').write_text("")
            _, inlier = SLAMData.load_LC_data(mg_root, params, ['a', 'b'], {})
        # Pairs are read intra-a, inter a-b, intra-b; each keeps its first occurrence only
        self.assertEqual(inlier.names, [('a', 'a'), ('a', 'b'), ('a', 'b')])
        np.testing.assert_array_equal(inlier.translations[:, 0].astype(float), [5.0, 1.0, 4.0])
        self.assertEqual(list(inlier.timestamps_a), [Decimal(0), Decimal(0), Decimal(1)])


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestGetLoopClosuresAndDefaultsLock(unittest.TestCase):
    """Locks SLAMData.get_loop_closures filtering of both sets and the constructor's first-stage default."""

    def setUp(self):
        self.alignment = _lc_from_names([("a", "b"), ("a", "a"), ("b", "b"), ("b", "a")])
        self.inlier = _lc_from_names([("b", "b"), ("a", "b"), ("a", "a")])
        self.slam_data = SLAMData(None, ['a', 'b'], [], self.alignment, self.inlier, {}, 0.0, None)

    def test_filters_both_sets_without_mutating_cache(self):
        expected = {LoopClosureFilterMode.ALL: ([("a", "b"), ("a", "a"), ("b", "b"), ("b", "a")], [("b", "b"), ("a", "b"), ("a", "a")]),
                    LoopClosureFilterMode.ONLY_INTER_LC: ([("a", "b"), ("b", "a")], [("a", "b")]),
                    LoopClosureFilterMode.ONLY_INTRA_LC: ([("a", "a"), ("b", "b")], [("b", "b"), ("a", "a")])}
        for mode, (alignment_names, inlier_names) in expected.items():
            with self.subTest(mode=mode):
                alignment, inlier = self.slam_data.get_loop_closures(mode)
                self.assertEqual(alignment.names, alignment_names)
                self.assertEqual(inlier.names, inlier_names)
                self.assertIsNot(alignment, self.alignment)
        self.assertEqual(self.slam_data.inlier_loop_closures.num_loop_closures, 3)
        self.assertEqual(self.slam_data.alignment_loop_closures.num_loop_closures, 4)

    def test_pre_opt_defaults_to_empty_list(self):
        self.assertEqual(self.slam_data.pre_opt_est_trajectories, [])
        self.assertIsInstance(self.slam_data.pre_opt_est_trajectories, list)
        self.assertIsNone(self.slam_data.mg_match)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestFromMeronomyGraphFirstStageFailureLock(unittest.TestCase):
    """Locks that any first-stage loading error (not only a missing file) degrades to a warning and no trajectories."""

    def test_value_error_is_warning(self):
        params = _FakeSystemParams('ds', 'seq', 'M', sparsified=False)
        buf = io.StringIO()
        with patch.object(SLAMData, 'load_system_params', return_value=params), \
             patch.object(SLAMData, 'load_est_data', return_value=[]), \
             patch.object(SLAMData, 'load_kimera_rpgo_first_stage_est_data', side_effect=ValueError("bad vertex")), \
             patch.object(SLAMData, 'load_LC_data', return_value=(MagicMock(), MagicMock())), \
             patch.object(SLAMData, 'load_timing_data', return_value={}), \
             patch.object(SLAMData, 'load_data_size', return_value=(0.0, None)), \
             patch.object(SLAMData, 'load_mg_match_stats', return_value=None), contextlib.redirect_stdout(buf):
            slam_data = SLAMData.from_MeronomyGraph(Path('/unused'), 'ds', 'seq', 'M', ['b', 'a'], {})
        self.assertEqual(slam_data.pre_opt_est_trajectories, [])
        self.assertEqual(slam_data.robot_names, ['a', 'b'])
        self.assertEqual(buf.getvalue(), "Warning: Could not load first-stage trajectories for seq M: bad vertex\n")


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestLoadTimingDataPrechecksLock(unittest.TestCase):
    """Locks load_timing_data's own missing/empty-file errors (not whatever reading would raise later)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mg_root: Path = Path(self.tmp.name)
        self.params = _FakeSystemParams('ds', 'seq', 'M', sparsified=False)
        results_root: Path = self.mg_root / 'results'
        self.paths: Dict[str, Path] = {
            'align': self.params.align_result_dir(results_root, 'a', 'a', {}) / 'a_a.runtime.txt',
            'mapping': self.params.mapping_result_dir(results_root, 'a', {}) / 'a.runtime.txt',
            'rpgo': self.params.rpgo_result_dir(results_root, ['a'], {}) / 'runtime.txt',
        }
        for path in self.paths.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x: 1.5\n")
        self.paths['rpgo'].write_text("2.5\n")

    def tearDown(self):
        self.tmp.cleanup()

    def _load(self) -> Dict:
        return SLAMData.load_timing_data(self.mg_root, self.params, ['a'], {})

    def test_valid(self):
        self.assertEqual(self._load(), {"align": {('ds', 'seq', 'a', 'a'): [1.5]}, "mapping": {('ds', 'seq', 'a'): 1.5},
                                        "offline_rpgo": {('ds', 'seq', 'a'): 2.5}})

    def test_missing_rpgo_runtime_message(self):
        self.paths['rpgo'].unlink()
        with self.assertRaises(FileNotFoundError) as ctx:
            self._load()
        self.assertEqual(str(ctx.exception), f"Missing runtime file: {self.paths['rpgo']}")

    def test_empty_file_messages(self):
        for key in ('mapping', 'align', 'rpgo'):
            with self.subTest(key=key):
                original: str = self.paths[key].read_text()
                self.paths[key].write_text("  \n\n")
                with self.assertRaises(ValueError) as ctx:
                    self._load()
                self.assertEqual(str(ctx.exception), "Empty runtime file for robot group ['a']")
                self.paths[key].write_text(original)


if __name__ == "__main__":
    unittest.main()
