import os
import pickle
from robotdataprocess.data_loading.DataLoaderSLAM import DataLoaderSLAM
from robotdataprocess.eval.GroundTruthLoader import GroundTruthLoader
import unittest
from unittest.mock import MagicMock, patch


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestGroundTruthLoader(unittest.TestCase):
    """GroundTruthLoader: SLAMEvaluator's load_gt_data_fn, loading each sequence's ground truth from its dataset."""

    def setUp(self) -> None:
        self.loader: GroundTruthLoader = GroundTruthLoader({"Scenario3": "airmuseum", "V1.7": "constellation"}, "/d")
        patcher = patch.object(DataLoaderSLAM, 'load_ground_truth')
        self.load_ground_truth: MagicMock = patcher.start()
        self.addCleanup(patcher.stop)

    def test_each_sequence_loads_from_its_own_dataset(self) -> None:
        for seq, name in [("Scenario3", "airmuseum"), ("V1.7", "constellation")]:
            with self.subTest(seq=seq):
                self.load_ground_truth.reset_mock()
                out: object = self.loader(seq, ["r1", "r2"])
                self.load_ground_truth.assert_called_once_with(name, seq, "/d", ["r1", "r2"])
                self.assertIs(self.load_ground_truth.return_value, out)

    def test_unknown_sequence_raises(self) -> None:
        with self.assertRaises(KeyError):
            self.loader("V9.9", ["r1"])
        self.load_ground_truth.assert_not_called()

    def test_survives_pickling(self) -> None:
        """run_evaluation hands it to a multiprocessing pool, which pickles it."""
        copy: GroundTruthLoader = pickle.loads(pickle.dumps(self.loader))
        copy("V1.7", ["r1"])
        self.load_ground_truth.assert_called_once_with("constellation", "V1.7", "/d", ["r1"])


if __name__ == "__main__":
    unittest.main()
