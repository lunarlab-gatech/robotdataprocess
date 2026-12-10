import numpy as np
import os
from robotdataprocess.utils.PathDataAlignResult import PathDataAlignResult, PoseRelationErrors, TrajErrorStatistics
from typing import Dict, List
import unittest

APE_RELATIONS: List[str] = ["full_transformation", "translation_part", "rotation_part", "rotation_angle_deg",
                            "rotation_angle_rad", "point_distance"]
STAT_NAMES: List[str] = ["rmse", "mean", "median", "std", "min", "max", "sse"]


def _stats(base: float) -> TrajErrorStatistics:
    """Statistics whose seven values are distinct (base + 0.1 * position), with rmse as an np.float64."""
    return TrajErrorStatistics(np.float64(base), base + 0.1, base + 0.2, base + 0.3, base + 0.4, base + 0.5,
                               base + 0.6)


def _relations(offset: float, with_ratio: bool) -> PoseRelationErrors:
    """One PoseRelationErrors with distinct statistics per relation; the error ratio only if with_ratio."""
    ratio: TrajErrorStatistics = _stats(offset + 60.0) if with_ratio else None
    return PoseRelationErrors(_stats(offset), _stats(offset + 10.0), _stats(offset + 20.0), _stats(offset + 30.0),
                              _stats(offset + 40.0), _stats(offset + 50.0), ratio)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestPathDataAlignResultToDict(unittest.TestCase):
    """to_dict: nested {metric: {relation: {stat: value}}} in declaration order, unset relations omitted."""

    def setUp(self) -> None:
        self.result: PathDataAlignResult = PathDataAlignResult(_relations(0.0, False), _relations(100.0, True))
        self.as_dict: Dict[str, Dict[str, Dict[str, float]]] = self.result.to_dict()

    def test_key_order(self) -> None:
        self.assertEqual(list(self.as_dict.keys()), ["APE", "RPE"])
        self.assertEqual(list(self.as_dict["APE"].keys()), APE_RELATIONS)
        self.assertEqual(list(self.as_dict["RPE"].keys()), APE_RELATIONS + ["point_distance_error_ratio"])
        for metric in self.as_dict.values():
            for stats in metric.values():
                self.assertEqual(list(stats.keys()), STAT_NAMES)

    def test_values_map_to_their_fields(self) -> None:
        self.assertEqual(self.as_dict["APE"]["full_transformation"],
                         {"rmse": 0.0, "mean": 0.1, "median": 0.2, "std": 0.3, "min": 0.4, "max": 0.5, "sse": 0.6})
        self.assertEqual(self.as_dict["APE"]["point_distance"]["max"], 50.5)
        self.assertEqual(self.as_dict["RPE"]["translation_part"]["median"], 110.2)
        self.assertEqual(self.as_dict["RPE"]["point_distance_error_ratio"]["sse"], 160.6)

    def test_values_are_the_stored_objects(self) -> None:
        # The statistic objects pass through unconverted (np.float64 stays np.float64)
        self.assertIs(self.as_dict["RPE"]["rotation_part"]["rmse"], self.result.RPE.rotation_part.rmse)
        self.assertIs(type(self.as_dict["APE"]["rotation_part"]["rmse"]), np.float64)

    def test_ape_with_error_ratio_keeps_it(self) -> None:
        both: Dict[str, Dict[str, Dict[str, float]]] = PathDataAlignResult(_relations(0.0, True),
                                                                           _relations(100.0, True)).to_dict()
        self.assertEqual(both["APE"]["point_distance_error_ratio"]["rmse"], 60.0)


if __name__ == "__main__":
    unittest.main()
