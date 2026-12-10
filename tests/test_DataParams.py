import numpy as np
import os
from robotdataprocess import CameraData
from robotdataprocess.data_loading.DataParams import DataParams
from robotdataprocess.data_loading.SensorCalibration import SensorCalibration
from typing import Any
import unittest
from unittest.mock import sentinel


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestDataParamsLoaders(unittest.TestCase):
    """ DataParams' load_* accessors, defaults and cached time_range. """

    def _data_params(self, **kwargs: Any) -> DataParams:
        """ A DataParams with sentinel streams and a minimal calibration; kwargs override any field. """
        calibration = SensorCalibration(_camera=CameraData.from_K_mono('camera', 2, 3, [1, 0, 1, 0, 1, 1, 0, 0, 1], [0] * 4),
                                        T_OPT_to_GTF=np.eye(4))
        fields: dict = {'_img_data': sentinel.img, '_depth_data': sentinel.depth, '_pose_data': sentinel.pose,
                        'calibration': calibration}
        fields.update(kwargs)
        return DataParams(**fields)

    def test_loaders_return_their_own_stream(self) -> None:
        params: DataParams = self._data_params(_lidar_data=sentinel.lidar)
        self.assertIs(params.load_img_data(), sentinel.img)
        self.assertIs(params.load_depth_data(), sentinel.depth)
        self.assertIs(params.load_pose_data(), sentinel.pose)
        self.assertIs(params.load_lidar_data(), sentinel.lidar)

    def test_missing_depth_and_lidar_raise(self) -> None:
        params: DataParams = self._data_params(_depth_data=None)
        with self.assertRaises(ValueError) as ctx:
            params.load_depth_data()
        self.assertEqual(str(ctx.exception), "No depth data loaded. Provide depth data or use LiDAR instead.")
        with self.assertRaises(ValueError) as ctx:
            params.load_lidar_data()
        self.assertEqual(str(ctx.exception), "No LiDAR data loaded. Provide LiDAR data or use depth instead.")

        # Missing image/pose streams are returned as None rather than raising
        empty: DataParams = self._data_params(_img_data=None, _pose_data=None)
        self.assertIsNone(empty.load_img_data())
        self.assertIsNone(empty.load_pose_data())

    def test_defaults(self) -> None:
        params: DataParams = self._data_params()
        self.assertEqual(params.dt, 1 / 6)
        self.assertIsNone(params.time_params)
        self.assertIsNone(params.time_range)
        self.assertIsNone(params._lidar_data)

    def test_time_range_is_cached(self) -> None:
        params: DataParams = self._data_params(_time_range=(1.5, 9.0))
        self.assertEqual(params.time_range, (1.5, 9.0))

        # NOTE: locks current behaviour; cached_property keeps the first value after _time_range changes
        params._time_range = (0.0, 1.0)
        self.assertEqual(params.time_range, (1.5, 9.0))


if __name__ == "__main__":
    unittest.main()
