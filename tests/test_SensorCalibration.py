import numpy as np
import os
from robotdataprocess import CameraData
from robotdataprocess.data_loading.SensorCalibration import CameraType, SensorCalibration
import unittest


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestSensorCalibration(unittest.TestCase):
    """SensorCalibration holds a robot's camera model(s) and extrinsics; the optional ones default to None."""

    def test_all_fields(self) -> None:
        rgb = CameraData.from_K_mono('camera', 2, 3, [1, 0, 1, 0, 1, 1, 0, 0, 1], [0] * 4)
        depth = CameraData.from_K_mono('camera', 2, 3, [2, 0, 1, 0, 2, 1, 0, 0, 1], [0] * 4)
        T_OPT_to_GTF, T_O_to_OPT, T_base_lidar = np.eye(4), 2 * np.eye(4), 3 * np.eye(4)
        calibration = SensorCalibration(_camera=rgb, T_OPT_to_GTF=T_OPT_to_GTF,
                                        T_O_to_OPT=T_O_to_OPT, T_base_lidar=T_base_lidar,
                                        _depth_camera=depth)
        self.assertIs(calibration.get_cam_params(CameraType.RGB), rgb)
        self.assertIs(calibration.get_cam_params(CameraType.DEPTH), depth)
        self.assertIs(calibration.T_OPT_to_GTF, T_OPT_to_GTF)
        self.assertIs(calibration.T_O_to_OPT, T_O_to_OPT)
        self.assertIs(calibration.T_base_lidar, T_base_lidar)

    def test_get_cam_params(self) -> None:
        rgb = CameraData.from_K_mono('camera', 2, 3, [1, 0, 1, 0, 1, 1, 0, 0, 1], [0] * 4)
        depth = CameraData.from_K_mono('camera', 2, 3, [2, 0, 1, 0, 2, 1, 0, 0, 1], [0] * 4)
        separate = SensorCalibration(_camera=rgb, T_OPT_to_GTF=np.eye(4), _depth_camera=depth)
        shared = SensorCalibration(_camera=rgb, T_OPT_to_GTF=np.eye(4))
        self.assertIs(separate.get_cam_params(CameraType.RGB), rgb)
        self.assertIs(separate.get_cam_params(CameraType.DEPTH), depth)
        self.assertIs(shared.get_cam_params(CameraType.RGB), rgb)
        self.assertIs(shared.get_cam_params(CameraType.DEPTH), rgb)

    def test_optional_fields_default_to_none(self) -> None:
        calibration = SensorCalibration(_camera=CameraData.from_K_mono('camera', 2, 3, [1, 0, 1, 0, 1, 1, 0, 0, 1], [0] * 4),
                                        T_OPT_to_GTF=np.eye(4))
        self.assertIsNone(calibration.T_O_to_OPT)
        self.assertIsNone(calibration.T_base_lidar)
        self.assertIsNone(calibration._depth_camera)


if __name__ == "__main__":
    unittest.main()
