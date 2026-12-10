import os
from pathlib import Path
from robotdataprocess.params.ResultsCache import ComputeStatus, ResultMismatchError, ResultsCache
import tempfile
import unittest
from unittest.mock import patch
import yaml


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestResultsCache(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self.cache = ResultsCache()

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_miss_calls_compute_fn_and_publishes_result(self):
        result_dir = self.root / "hashabc"
        calls = []

        def compute_fn(tmp_dir):
            calls.append(tmp_dir)
            (tmp_dir / "output.txt").write_text("real output")

        status = self.cache.check_exists_or_compute(result_dir, {"a": 1}, compute_fn)

        self.assertEqual(status, ComputeStatus.COMPUTED)
        self.assertEqual(len(calls), 1)
        self.assertEqual((result_dir / "output.txt").read_text(), "real output")
        self.assertTrue((result_dir / "params.yaml").exists())
        self.assertEqual(self.cache.hits, 0)
        self.assertEqual(self.cache.misses, 1)

    def test_hit_does_not_call_compute_fn(self):
        result_dir = self.root / "hashabc"

        def compute_fn(tmp_dir):
            (tmp_dir / "output.txt").write_text("real output")

        self.cache.check_exists_or_compute(result_dir, {"a": 1}, compute_fn)

        calls = []
        status = self.cache.check_exists_or_compute(result_dir, {"a": 1}, lambda tmp_dir: calls.append(tmp_dir))

        self.assertEqual(status, ComputeStatus.REUSED)
        self.assertEqual(calls, [])
        self.assertEqual(self.cache.hits, 1)
        self.assertEqual(self.cache.misses, 1)

    def test_mismatch_raises_result_mismatch_error(self):
        """ Synthetic collision: a result_dir whose stored params.yaml disagrees with the params requesting it. """
        result_dir = self.root / "hashabc"
        self.cache.check_exists_or_compute(result_dir, {"a": 1}, lambda tmp_dir: None)

        with self.assertRaises(ResultMismatchError) as ctx:
            self.cache.check_exists_or_compute(result_dir, {"a": 2}, lambda tmp_dir: None)

        self.assertIn("a", str(ctx.exception))
        # First call was a miss (result_dir didn't exist yet); the second raises before it could
        # ever count as a hit.
        self.assertEqual(self.cache.hits, 0)
        self.assertEqual(self.cache.misses, 1)

    def test_compute_fn_exception_cleans_up_tmp_dir_and_propagates(self):
        result_dir = self.root / "hashabc"

        def compute_fn(tmp_dir):
            raise ValueError("boom")

        with self.assertRaises(ValueError):
            self.cache.check_exists_or_compute(result_dir, {"a": 1}, compute_fn)

        self.assertFalse(result_dir.exists())
        leftover_tmp_dirs = [p for p in self.root.iterdir() if p.name.startswith(".tmp-")]
        self.assertEqual(leftover_tmp_dirs, [])
        self.assertEqual(self.cache.hits, 0)
        self.assertEqual(self.cache.misses, 0)

    def test_redundant_race_is_dry_rerun_not_errored(self):
        """
        Simulate two workers racing on the same result: while our own compute_fn is running,
        another worker "finishes first" and publishes result_dir out from under us. Our own
        os.rename should then hit an already-occupied destination, detect the match, and treat
        it as a dry rerun (we did compute, but nothing of ours got published) rather than an error.
        """
        result_dir = self.root / "hashabc"
        resolved_params = {"a": 1}

        def compute_fn(tmp_dir):
            other_cache = ResultsCache()
            other_cache.check_exists_or_compute(result_dir, resolved_params, lambda t: None)
            (tmp_dir / "output.txt").write_text("our own redundant output")

        status = self.cache.check_exists_or_compute(result_dir, resolved_params, compute_fn)

        self.assertEqual(status, ComputeStatus.DRY_RERUN)
        self.assertEqual(self.cache.hits, 0)
        self.assertEqual(self.cache.misses, 1)

    def test_genuine_os_error_is_not_swallowed_as_a_race(self):
        result_dir = self.root / "hashabc"

        with patch("os.rename", side_effect=OSError("disk exploded")):
            with self.assertRaises(OSError) as ctx:
                self.cache.check_exists_or_compute(result_dir, {"a": 1}, lambda tmp_dir: None)

        self.assertIn("not a concurrent-writer race", str(ctx.exception))
        self.assertFalse(result_dir.exists())

    def test_summary(self):
        result_dir_a = self.root / "hasha"
        result_dir_b = self.root / "hashb"
        self.cache.check_exists_or_compute(result_dir_a, {"a": 1}, lambda tmp_dir: None)  # miss
        self.cache.check_exists_or_compute(result_dir_a, {"a": 1}, lambda tmp_dir: None)  # hit
        self.cache.check_exists_or_compute(result_dir_b, {"a": 2}, lambda tmp_dir: None)  # miss

        self.assertEqual(self.cache.hits, 1)
        self.assertEqual(self.cache.misses, 2)
        self.assertIn("1/3", self.cache.get_summary())

    # ------------------------------------------------------------------
    # save_results / force_rerun default resolution
    # ------------------------------------------------------------------

    def test_save_results_defaults_to_not_force_rerun(self):
        self.assertTrue(ResultsCache(force_rerun=False).save_results)
        self.assertFalse(ResultsCache(force_rerun=True).save_results)

    def test_save_results_explicit_override_wins_over_default(self):
        self.assertTrue(ResultsCache(force_rerun=True, save_results=True).save_results)
        self.assertFalse(ResultsCache(force_rerun=False, save_results=False).save_results)

    # ------------------------------------------------------------------
    # The five ComputeStatus outcomes
    # ------------------------------------------------------------------

    def test_reused_hit_no_force_rerun(self):
        """ REUSED: result_dir exists, force_rerun is False -- reused as-is, compute_fn never runs. """
        result_dir = self.root / "hashabc"
        self.cache.check_exists_or_compute(result_dir, {"a": 1}, lambda tmp_dir: (tmp_dir / "output.txt").write_text("v1"))

        calls = []
        status = self.cache.check_exists_or_compute(result_dir, {"a": 1}, lambda tmp_dir: calls.append(tmp_dir))

        self.assertEqual(status, ComputeStatus.REUSED)
        self.assertEqual(calls, [])
        self.assertEqual((result_dir / "output.txt").read_text(), "v1")
        self.assertEqual(self.cache.hits, 1)
        self.assertEqual(self.cache.misses, 1)

    def test_computed_miss_no_existing_result(self):
        """ COMPUTED: no result_dir existed; compute_fn runs and its output is published. """
        result_dir = self.root / "hashabc"

        status = self.cache.check_exists_or_compute(
            result_dir, {"a": 1}, lambda tmp_dir: (tmp_dir / "output.txt").write_text("v1"))

        self.assertEqual(status, ComputeStatus.COMPUTED)
        self.assertEqual((result_dir / "output.txt").read_text(), "v1")
        self.assertEqual(self.cache.hits, 0)
        self.assertEqual(self.cache.misses, 1)

    def test_dry_run_miss_computes_but_does_not_publish(self):
        """ DRY_RUN: no result_dir existed; compute_fn runs but nothing gets published. """
        cache = ResultsCache(force_rerun=False, save_results=False)
        result_dir = self.root / "hashabc"
        calls = []

        def compute_fn(tmp_dir):
            calls.append(tmp_dir)
            (tmp_dir / "output.txt").write_text("v1")

        status = cache.check_exists_or_compute(result_dir, {"a": 1}, compute_fn)

        self.assertEqual(status, ComputeStatus.DRY_RUN)
        self.assertEqual(len(calls), 1)
        self.assertFalse(result_dir.exists())
        leftover_tmp_dirs = [p for p in self.root.iterdir() if p.name.startswith(".tmp-")]
        self.assertEqual(leftover_tmp_dirs, [])
        self.assertEqual(cache.hits, 0)
        self.assertEqual(cache.misses, 1)

    def test_dry_rerun_force_rerun_default_discards_without_touching_existing_result(self):
        """ DRY_RERUN: result_dir exists, force_rerun recomputes it (default save_results=False
        when force_rerun=True), but the recompute is discarded -- the old result_dir is left
        byte-for-byte untouched. """
        result_dir = self.root / "hashabc"
        self.cache.check_exists_or_compute(result_dir, {"a": 1}, lambda tmp_dir: (tmp_dir / "output.txt").write_text("v1"))

        rerun_cache = ResultsCache(force_rerun=True)
        self.assertFalse(rerun_cache.save_results)
        calls = []

        def compute_fn(tmp_dir):
            calls.append(tmp_dir)
            (tmp_dir / "output.txt").write_text("v2 -- should never be published")

        status = rerun_cache.check_exists_or_compute(result_dir, {"a": 1}, compute_fn)

        self.assertEqual(status, ComputeStatus.DRY_RERUN)
        self.assertEqual(len(calls), 1)  # compute_fn genuinely ran
        self.assertEqual((result_dir / "output.txt").read_text(), "v1")  # old result untouched
        leftover_tmp_dirs = [p for p in self.root.iterdir() if p.name.startswith(".tmp-")]
        self.assertEqual(leftover_tmp_dirs, [])
        self.assertEqual(rerun_cache.hits, 0)
        self.assertEqual(rerun_cache.misses, 1)

    def test_recomputed_force_rerun_with_save_results_overwrites_existing_result(self):
        """ RECOMPUTED: result_dir exists, force_rerun=True and save_results=True together
        recompute AND overwrite it -- a regression test for the os.rename-onto-a-non-empty-dir
        case, which needs the explicit rmtree(result_dir) before publishing. """
        result_dir = self.root / "hashabc"
        self.cache.check_exists_or_compute(
            result_dir, {"a": 1},
            lambda tmp_dir: (tmp_dir / "output.txt").write_text("v1"))
        self.assertEqual((result_dir / "output.txt").read_text(), "v1")

        overwrite_cache = ResultsCache(force_rerun=True, save_results=True)
        calls = []

        def compute_fn(tmp_dir):
            calls.append(tmp_dir)
            (tmp_dir / "output.txt").write_text("v2 -- the new, overwritten result")

        status = overwrite_cache.check_exists_or_compute(result_dir, {"a": 1}, compute_fn)

        self.assertEqual(status, ComputeStatus.RECOMPUTED)
        self.assertEqual(len(calls), 1)
        # The overwrite actually took effect -- this is the crux of the regression test.
        self.assertEqual((result_dir / "output.txt").read_text(), "v2 -- the new, overwritten result")
        self.assertTrue((result_dir / "params.yaml").exists())
        leftover_tmp_dirs = [p for p in self.root.iterdir() if p.name.startswith(".tmp-")]
        self.assertEqual(leftover_tmp_dirs, [])
        self.assertEqual(overwrite_cache.hits, 0)
        self.assertEqual(overwrite_cache.misses, 1)

    def test_recomputed_overwrite_removes_stale_files_not_just_add_new_ones(self):
        """ The overwrite must be a real replacement (via rmtree + rename), not a merge -- a file
        only present in the old result should not survive alongside the new result's files. """
        result_dir = self.root / "hashabc"
        self.cache.check_exists_or_compute(
            result_dir, {"a": 1},
            lambda tmp_dir: (tmp_dir / "stale_only_in_v1.txt").write_text("stale"))
        self.assertTrue((result_dir / "stale_only_in_v1.txt").exists())

        overwrite_cache = ResultsCache(force_rerun=True, save_results=True)
        overwrite_cache.check_exists_or_compute(
            result_dir, {"a": 1},
            lambda tmp_dir: (tmp_dir / "output.txt").write_text("v2"))

        self.assertFalse((result_dir / "stale_only_in_v1.txt").exists())
        self.assertEqual((result_dir / "output.txt").read_text(), "v2")


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestResultsCacheLock(unittest.TestCase):
    """ Locks ResultsCache's publish-failure cleanup, failed-dir handling, diff and summary formats. """

    def setUp(self):
        self._tmpdir: tempfile.TemporaryDirectory = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.root: Path = Path(self._tmpdir.name)
        self.cache: ResultsCache = ResultsCache()

    def test_non_os_error_while_publishing_cleans_tmp_and_reraises(self):
        # yaml cannot represent a bare object(), so writing params.yaml fails with a non-OSError
        result_dir: Path = self.root / "stage" / "hashabc"
        with self.assertRaises(yaml.representer.RepresenterError):
            self.cache.check_exists_or_compute(result_dir, {"a": object()},
                                               lambda tmp_dir: (tmp_dir / "out.txt").write_text("x"))
        self.assertFalse(result_dir.exists())
        self.assertEqual(list(result_dir.parent.iterdir()), [])
        self.assertEqual((self.cache.hits, self.cache.misses), (0, 0))

    def test_failed_compute_kept_as_failed_dir_replacing_older(self):
        result_dir: Path = self.root / "hashabc"
        for attempt in ["first", "second"]:
            def compute_fn(tmp_dir: Path, attempt: str = attempt) -> None:
                (tmp_dir / f"{attempt}.txt").write_text(attempt)
                raise ValueError(attempt)
            with self.assertRaises(ValueError):
                self.cache.check_exists_or_compute(result_dir, {"a": 1}, compute_fn)
        failed_dir: Path = self.root / ".failed-hashabc"
        self.assertEqual(sorted(p.name for p in failed_dir.iterdir()), ["second.txt"])
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), [".failed-hashabc"])

    def test_published_params_yaml_is_resolved_params(self):
        result_dir: Path = self.root / "a" / "b" / "hashabc"
        resolved: dict = {"z": [1, 2.5], "a": "s", "n": None}
        status: ComputeStatus = self.cache.check_exists_or_compute(result_dir, resolved, lambda tmp_dir: None)
        self.assertIs(status, ComputeStatus.COMPUTED)
        self.assertEqual((result_dir / "params.yaml").read_text(), "a: s\nn: null\nz:\n- 1\n- 2.5\n")
        self.assertEqual(sorted(p.name for p in result_dir.iterdir()), ["params.yaml"])

    def test_diff_between_dicts(self):
        diffs: dict = ResultsCache._diff_between_dicts({"a": 1, "b": 2, "d": None}, {"a": 1, "b": 3, "c": 4, "d": None})
        self.assertEqual(sorted(diffs.keys()), ["b", "c"])
        self.assertEqual(diffs["b"], (2, 3))
        self.assertEqual(diffs["c"][1], 4)
        self.assertIs(type(diffs["c"][0]), object)
        self.assertEqual(ResultsCache._diff_between_dicts({}, {}), {})

    def test_mismatch_message(self):
        result_dir: Path = self.root / "hashabc"
        result_dir.mkdir()
        (result_dir / "params.yaml").write_text("b: 2\na: 1\n")
        with self.assertRaises(ResultMismatchError) as ctx:
            self.cache.check_existing_result(result_dir, {"a": 1, "b": 3, "c": 0})
        message: str = str(ctx.exception)
        self.assertTrue(message.startswith(f"{result_dir}: stored params.yaml disagrees with the current resolved "
                                           f"params on ['b', 'c'] -- this should be impossible outside a hash "
                                           f"collision or canonicalization bug: "))
        self.assertIsInstance(ctx.exception, RuntimeError)
        self.cache.check_existing_result(result_dir, {"b": 2, "a": 1})

    def test_diff_none_vs_missing_key(self):
        self.assertEqual(set(ResultsCache._diff_between_dicts({"x": None}, {})), {"x"})
        self.assertEqual(set(ResultsCache._diff_between_dicts({}, {"x": None})), {"x"})
        self.assertEqual(ResultsCache._diff_between_dicts({"x": None}, {"x": None}), {})

    def _write_stored(self, result_dir: Path, params: dict) -> None:
        """ Creates result_dir holding params as its stored params.yaml. """
        result_dir.mkdir(parents=True)
        with open(result_dir / "params.yaml", 'w') as f:
            yaml.safe_dump(params, f)

    def test_mismatch_full_message_existing_then_current(self):
        result_dir: Path = self.root / "hashabc"
        self._write_stored(result_dir, {"b": 2})
        with self.assertRaises(ResultMismatchError) as ctx:
            self.cache.check_existing_result(result_dir, {"b": 3})
        self.assertEqual(str(ctx.exception),
                         f"{result_dir}: stored params.yaml disagrees with the current resolved params on ['b'] -- "
                         f"this should be impossible outside a hash collision or canonicalization bug: {{'b': (2, 3)}}")

    def test_mismatch_message_keys_sorted(self):
        result_dir: Path = self.root / "hashabc"
        stored: dict = {"q": 1, "d": 1, "x": 1, "a": 1, "m": 1, "f": 1}
        self._write_stored(result_dir, stored)
        current: dict = {}
        for key in stored:
            current[key] = 2
        with self.assertRaises(ResultMismatchError) as ctx:
            self.cache.check_existing_result(result_dir, current)
        self.assertIn(" on ['a', 'd', 'f', 'm', 'q', 'x'] -- ", str(ctx.exception))

    def test_force_rerun_still_checks_stored_params(self):
        for save_results in [True, False]:
            with self.subTest(save_results=save_results):
                result_dir: Path = self.root / f"hash_{save_results}"
                self._write_stored(result_dir, {"a": 2})
                calls: list = []
                cache: ResultsCache = ResultsCache(force_rerun=True, save_results=save_results)
                with self.assertRaises(ResultMismatchError):
                    cache.check_exists_or_compute(result_dir, {"a": 1}, calls.append)
                self.assertEqual(calls, [])
                self.assertEqual(yaml.safe_load((result_dir / "params.yaml").read_text()), {"a": 2})
                self.assertEqual((cache.hits, cache.misses), (0, 0))

    def test_race_with_mismatching_winner_raises_and_cleans_tmp(self):
        result_dir: Path = self.root / "hashabc"

        def compute_fn(tmp_dir: Path) -> None:
            ResultsCache().check_exists_or_compute(result_dir, {"a": 2}, lambda t: None)
            (tmp_dir / "ours.txt").write_text("ours")

        with self.assertRaises(ResultMismatchError):
            self.cache.check_exists_or_compute(result_dir, {"a": 1}, compute_fn)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["hashabc"])
        self.assertEqual(sorted(p.name for p in result_dir.iterdir()), ["params.yaml"])
        self.assertEqual((self.cache.hits, self.cache.misses), (0, 0))

    def test_race_with_matching_winner_cleans_tmp(self):
        result_dir: Path = self.root / "hashabc"

        def compute_fn(tmp_dir: Path) -> None:
            ResultsCache().check_exists_or_compute(result_dir, {"a": 1}, lambda t: None)
            (tmp_dir / "ours.txt").write_text("ours")

        self.assertIs(self.cache.check_exists_or_compute(result_dir, {"a": 1}, compute_fn), ComputeStatus.DRY_RERUN)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["hashabc"])
        self.assertEqual(sorted(p.name for p in result_dir.iterdir()), ["params.yaml"])

    def test_summary_format(self):
        self.assertEqual(self.cache.get_summary(), "results cache: 0/0 stages reused (0%)")
        self.cache.hits, self.cache.misses = 2, 1
        self.assertEqual(self.cache.get_summary(), "results cache: 2/3 stages reused (67%)")
        self.cache.hits, self.cache.misses = 0, 4
        self.assertEqual(self.cache.get_summary(), "results cache: 0/4 stages reused (0%)")

    def test_constructor_defaults(self):
        self.assertEqual((self.cache.hits, self.cache.misses, self.cache.force_rerun, self.cache.save_results),
                         (0, 0, False, True))
        self.assertEqual([status.value for status in ComputeStatus],
                         ["reused", "recomputed", "computed", "dry_run", "dry_rerun"])


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestResultMismatchError(unittest.TestCase):
    """ ResultMismatchError's hierarchy (moved from MeronomyGraph's errors test). """

    def test_hierarchy(self):
        self.assertIs(ResultMismatchError.__bases__[0], RuntimeError)
        with self.assertRaises(RuntimeError):
            raise ResultMismatchError("x")


if __name__ == '__main__':
    unittest.main()
