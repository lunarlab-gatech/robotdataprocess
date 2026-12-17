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

    def test_camera_pose_composes_the_extrinsic_onto_odometry(self) -> None:
        """Right-multiplied, so a rotated odometry pose moves the camera offset with it."""
        camera = CameraData.from_K_mono('camera', 2, 3, [1, 0, 1, 0, 1, 1, 0, 0, 1], [0] * 4)
        T_O_to_OPT = np.eye(4)
        T_O_to_OPT[:3, 3] = [1.0, 0.0, 0.0]
        odom = np.array([[0.0, -1.0, 0.0, 5.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        pose = SensorCalibration(_camera=camera, T_OPT_to_GTF=np.eye(4), T_O_to_OPT=T_O_to_OPT).camera_pose(odom)
        np.testing.assert_array_equal(pose[:3, 3], [5.0, 1.0, 0.0])
        np.testing.assert_array_equal(pose[:3, :3], odom[:3, :3])

    def test_camera_pose_is_the_odometry_pose_without_an_extrinsic(self) -> None:
        """A dataset whose odometry already poses the camera has no extrinsic to apply."""
        camera = CameraData.from_K_mono('camera', 2, 3, [1, 0, 1, 0, 1, 1, 0, 0, 1], [0] * 4)
        odom = 3 * np.eye(4)
        pose = SensorCalibration(_camera=camera, T_OPT_to_GTF=np.eye(4)).camera_pose(odom)
        np.testing.assert_array_equal(pose, odom)


if __name__ == "__main__":
    unittest.main()
