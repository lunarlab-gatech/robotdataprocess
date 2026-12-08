from __future__ import annotations

from enum import Enum
import os
from pathlib import Path
import shutil
import tempfile
from typing import Callable
import yaml


class ResultMismatchError(RuntimeError):
    """ Raised when a results-cache directory's stored params disagree with the params requesting it. """
    pass


class ComputeStatus(Enum):
    """ Outcome of a single check_exists_or_compute call, one of (result_dir existed?, compute_fn
    ran?, output published?). Of the 2**3=8 combinations, 3 are impossible in this pipeline:
    compute_fn not running but its output still being "published" (2, one per hit/miss) and a
    miss where compute_fn doesn't run at all (1, since a miss always triggers computation here)
    -- leaving these 5. """
    REUSED = "reused"          # result_dir already existed: reused as-is, compute_fn never ran
    RECOMPUTED = "recomputed"  # compute_fn ran and its output was published, overwriting a result_dir that already existed
    COMPUTED = "computed"      # compute_fn ran and its output was published; no result_dir existed before
    DRY_RUN = "dry_run"        # compute_fn ran but nothing was published; no result_dir existed before or after
    DRY_RERUN = "dry_rerun"    # compute_fn ran but nothing we wrote was published, and a result_dir exists anyway --
                               # either it already existed and was left untouched, or another worker published its
                               # own computation first and ours was discarded


class ResultsCache:
    """
    Implements a hash-directory lookup / write-on-miss protocol: a result is addressed by a
    directory path computed from its content hash. A hit compares the existing directory's
    stored params against the current resolved params and reuses it; a miss computes the result
    into a temporary directory and atomically publishes it. Two workers racing to produce the
    same content simply redo the same work and the loser's write is discarded once it detects
    the winner already published -- there is no lock and no wait for a concurrent writer, since
    the destination only ever exists once it is fully complete (see the atomic rename below).

    One instance is meant to be shared across every stage call within a single run, so hits and
    misses can be reported at the end via get_summary().
    """

    hits: int
    misses: int
    force_rerun: bool
    save_results: bool

    def __init__(self, force_rerun: bool = False, save_results: bool | None = None):
        """
        Args:
            force_rerun: If True, every call to check_exists_or_compute recomputes even if
                result_dir already exists (e.g. for visualization/debugging, where a stale
                cached result isn't good enough). Whether that recompute gets published is
                controlled independently by save_results. Recomputed results still count as
                misses in get_summary() -- they were genuinely (re)computed, not reused.
            save_results: Whether a fresh computation (a normal miss, or a forced rerun) gets
                published to result_dir. Defaults to `not force_rerun` -- a normal run publishes
                as before, a forced rerun discards as before. Pass True to force a rerun that
                also overwrites an existing result_dir with the new computation. Pass False for
                a dry run that computes (if there's no cached result to reuse) but never writes
                to result_dir.
        """
        self.hits = 0
        self.misses = 0
        self.force_rerun = force_rerun
        self.save_results = save_results if save_results is not None else not force_rerun

    def get_summary(self) -> str:
        """ One-line human-readable summary of this cache's hits/misses so far. """
        total = self.hits + self.misses
        pct = 100 * self.hits / total if total else 0.0
        return f"results cache: {self.hits}/{total} stages reused ({pct:.0f}%)"

    @staticmethod
    def _diff_between_dicts(existing: dict, current: dict) -> dict:
        """ Return {key: (existing_value, current_value)} for every key that differs between the two dicts. """
        diffs = {}
        for key in existing.keys() | current.keys():
            missing = object()  # sentinel so a key present in only one dict still shows up as a diff
            if existing.get(key, missing) != current.get(key, missing):
                diffs[key] = (existing.get(key, missing), current.get(key, missing))
        return diffs

    def check_existing_result(self, result_dir: Path, resolved_params: dict) -> None:
        """
        Compare a result directory's stored params.yaml against the current invocation's
        resolved params. This is the hard-error path for the (should be essentially impossible)
        case of a hash collision or canonicalization bug, not a normal miss.

        Args:
            result_dir: A result directory that already exists at its hash-addressed path.
            resolved_params: The current invocation's resolved params dict.
        Raises:
            ResultMismatchError: If result_dir's stored params.yaml doesn't match resolved_params.
        """
        with open(result_dir / "params.yaml") as f:
            existing = yaml.safe_load(f)
        diffs = self._diff_between_dicts(existing, resolved_params)
        if diffs:
            raise ResultMismatchError(
                f"{result_dir}: stored params.yaml disagrees with the current resolved params on "
                f"{sorted(diffs.keys())} -- this should be impossible outside a hash collision or "
                f"canonicalization bug: {diffs}"
            )

    def check_exists_or_compute(self, result_dir: Path, resolved_params: dict, compute_fn: Callable[[Path], None]) -> ComputeStatus:
        """
        Reuse result_dir if it already exists, matches resolved_params, and self.force_rerun is
        False; otherwise call compute_fn(tmp_dir) to (re)compute a fresh result. Whether that
        fresh result actually gets published to result_dir is controlled independently by
        self.save_results (e.g. a live debug visualization can force_rerun without ever touching
        the cached result_dir; force_rerun + save_results together can force a rerun that
        overwrites it).

        Args:
            result_dir: The hash-addressed directory this result belongs at.
            resolved_params: The current invocation's resolved params; written out as
                result_dir's params.yaml on publish, and compared against the stored one
                whenever result_dir already exists.
            compute_fn: Called with a fresh temporary directory to populate whenever a fresh
                result is needed. Must write all of the stage's real output files into that
                directory; params.yaml is added automatically and should not be written by
                compute_fn.
        Returns:
            The ComputeStatus describing what happened -- see its docstring. A race with another
            worker that published the same result_dir first while we were computing is reported
            as DRY_RERUN: we did compute, but our output was discarded rather than published.
        Raises:
            ResultMismatchError: See check_existing_result.
        """

        # If results exist, make sure they match the expected parameter configuration -- true
        # regardless of force_rerun, since result_dir is addressed by resolved_params' hash, so
        # its stored params.yaml should always match. Only whether to reuse it (vs. recompute)
        # depends on force_rerun.
        result_existed = result_dir.exists()
        if result_existed:
            self.check_existing_result(result_dir, resolved_params)
            if not self.force_rerun:
                self.hits += 1
                return ComputeStatus.REUSED

        # Make the paremt directory for the results
        result_dir.parent.mkdir(parents=True, exist_ok=True)

        # tmp_dir lives alongside result_dir (same filesystem) so the final rename is a true
        # atomic rename, not a cross-filesystem copy.
        tmp_dir = Path(tempfile.mkdtemp(prefix=".tmp-", dir=result_dir.parent))

        # Run function (preserving failures if they occur)
        try:
            compute_fn(tmp_dir)
        except Exception:
            failed_dir = tmp_dir.parent / f".failed-{result_dir.name}"
            shutil.rmtree(failed_dir, ignore_errors=True)
            tmp_dir.rename(failed_dir)
            raise

        if not self.save_results:
            # Dry run (or the default discard-on-forced-rerun behavior): compute_fn's side
            # effects (e.g. live rerun visualization) already happened, but nothing it wrote
            # gets published -- result_dir, if it already existed, is left byte-for-byte
            # untouched.
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self.misses += 1
            return ComputeStatus.DRY_RERUN if result_existed else ComputeStatus.DRY_RUN

        # Publish tmp_dir to result_dir.
        try:
            with open(tmp_dir / "params.yaml", 'w') as f:
                yaml.safe_dump(resolved_params, f)

            if result_existed:
                # Only reachable with force_rerun=True and save_results=True: an explicit
                # overwrite of an existing result. os.rename only replaces an empty directory
                # on POSIX, so the old one has to be cleared first. This is an opt-in overwrite,
                # not the concurrent-first-publish race the except block below guards against,
                # so it intentionally forgoes atomicity for this one case.
                shutil.rmtree(result_dir)
            os.rename(tmp_dir, result_dir)

        # In case another worker beat us to it (only possible when result_dir didn't already
        # exist -- the explicit overwrite above has no such race to detect)...
        except OSError as e:
            # Check a different error didn't occur
            if not result_dir.exists():
                raise OSError(f"failed to publish {tmp_dir} to {result_dir}: not a concurrent-writer race") from e

            # Another worker published this same hash first -- redundant work, not an error.
            # Confirm it's genuinely the same content before discarding ours; clean up tmp_dir
            # either way, including if check_existing_result itself raises ResultMismatchError.
            try:
                self.check_existing_result(result_dir, resolved_params)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            self.misses += 1
            return ComputeStatus.DRY_RERUN
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

        # If we get this far, we published (a normal miss, or an explicit force_rerun overwrite).
        self.misses += 1
        return ComputeStatus.RECOMPUTED if result_existed else ComputeStatus.COMPUTED
