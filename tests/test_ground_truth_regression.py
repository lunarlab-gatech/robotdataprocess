from contextlib import contextmanager
from decimal import Decimal
import json
import numpy as np
import os
from pathlib import Path
from robotdataprocess import CameraData, PathData
from robotdataprocess.data_loading.DataLoaderSLAM import DataLoaderSLAM
from types import SimpleNamespace
from typing import Iterator
import unittest
from unittest.mock import patch


class GroundTruthRegression:
    """
    Real excerpts of each public dataset's ground-truth inputs (tests/files/ground_truth, laid out like the datasets),
    and the exact ground truth the loaders returned for them before ground-truth loading moved into the library.

    Attributes:
        DATA_DIR: The excerpts, as a data_dir holding the dataset folders.
        EXPECTED: {dataset_name: {dataset_ver: {robot: record}}} of the expected ground truth (see record).
    """

    DATA_DIR: Path = Path(__file__).parent / 'files' / 'ground_truth'
    EXPECTED: Path = DATA_DIR / 'expected.json'

    @staticmethod
    @contextmanager
    def patched() -> Iterator[None]:
        """Fakes the camera intrinsics read from bags, which ground truth does not depend on."""
        camera_info = SimpleNamespace(width=848, height=480, K=np.array([[400.0, 0.0, 424.0], [0.0, 400.0, 240.0],
                                                                         [0.0, 0.0, 1.0]]), D=np.zeros(5))
        with patch.object(CameraData, 'from_ros1_bag', return_value=camera_info):
            yield

    @staticmethod
    def record(gt: PathData) -> dict:
        """A trajectory's exact values: timestamps as normalized Decimal strings, poses as float64 (exact in JSON)."""
        return {"timestamps": [format(Decimal(t).normalize(), 'f') for t in gt.timestamps],
                "positions": np.asarray(gt.positions, dtype=np.float64).tolist(),
                "orientations": np.asarray(gt.orientations, dtype=np.float64).tolist()}

    @staticmethod
    def load(dataset_name: str, dataset_ver: str, robots: list) -> dict:
        """{robot: record} of the excerpts' ground truth, as load_ground_truth returns it."""
        with GroundTruthRegression.patched():
            gts: list = DataLoaderSLAM.load_ground_truth(dataset_name, dataset_ver, GroundTruthRegression.DATA_DIR,
                                                         robots)
        return {robot: GroundTruthRegression.record(gt) for robot, gt in zip(robots, gts)}


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestGroundTruthRegression(unittest.TestCase):
    """Each public dataset's ground truth, cropped and in its FLU frame, exactly as before the refactor."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.expected: dict = json.loads(GroundTruthRegression.EXPECTED.read_text())

    def check(self, dataset_name: str, dataset_ver: str) -> None:
        """Loads one sequence's excerpts and compares every robot's ground truth exactly."""
        expected: dict = self.expected[dataset_name][dataset_ver]
        self.assertEqual(expected, GroundTruthRegression.load(dataset_name, dataset_ver, list(expected)))

    def test_airmuseum(self) -> None:
        """Each robot's IMU pose with its own axes remapped to FLU."""
        self.check("airmuseum", "Scenario3")

    def test_hercules(self) -> None:
        """NED poses in FLU, cropped to each robot's own span."""
        self.check("hercules", "V2.4.F")

    def test_kimera_multi(self) -> None:
        """Nanosecond timestamps, uncropped."""
        self.check("kimera_multi", "campus_tunnels_1207_compressed")


if __name__ == "__main__":
    unittest.main()
