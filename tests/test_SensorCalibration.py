from decimal import Decimal
import numpy as np
import os
from robotdataprocess import CameraData, CoordinateFrame, PathData
from robotdataprocess.data_loading.SensorCalibration import CameraType, SensorCalibration
from scipy.spatial.transform import Rotation as R
import unittest


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestSensorCalibration(unittest.TestCase):
    """SensorCalibration holds a robot's camera model(s) and extrinsics; the optional ones default to None."""

    def test_all_fields(self) -> None:
        rgb = CameraData.from_K_mono('camera', 2, 3, [1, 0, 1, 0, 1, 1, 0, 0, 1], [0] * 4)
        depth = CameraData.from_K_mono('camera', 2, 3, [2, 0, 1, 0, 2, 1, 0, 0, 1], [0] * 4)
        T_OPT_to_FLU, T_O_to_OPT, T_base_lidar = np.eye(4), 2 * np.eye(4), 3 * np.eye(4)
        calibration = SensorCalibration(_camera=rgb, T_OPT_to_FLU=T_OPT_to_FLU,
                                        T_O_to_OPT=T_O_to_OPT, T_base_lidar=T_base_lidar,
                                        _depth_camera=depth)
        self.assertIs(calibration.get_cam_params(CameraType.RGB), rgb)
        self.assertIs(calibration.get_cam_params(CameraType.DEPTH), depth)
        self.assertIs(calibration.T_OPT_to_FLU, T_OPT_to_FLU)
        self.assertIs(calibration.T_O_to_OPT, T_O_to_OPT)
        self.assertIs(calibration.T_base_lidar, T_base_lidar)

    def test_get_cam_params(self) -> None:
        rgb = CameraData.from_K_mono('camera', 2, 3, [1, 0, 1, 0, 1, 1, 0, 0, 1], [0] * 4)
        depth = CameraData.from_K_mono('camera', 2, 3, [2, 0, 1, 0, 2, 1, 0, 0, 1], [0] * 4)
        separate = SensorCalibration(_camera=rgb, T_OPT_to_FLU=np.eye(4), _depth_camera=depth)
        shared = SensorCalibration(_camera=rgb, T_OPT_to_FLU=np.eye(4))
        self.assertIs(separate.get_cam_params(CameraType.RGB), rgb)
        self.assertIs(separate.get_cam_params(CameraType.DEPTH), depth)
        self.assertIs(shared.get_cam_params(CameraType.RGB), rgb)
        self.assertIs(shared.get_cam_params(CameraType.DEPTH), rgb)

    def test_optional_fields_default_to_none(self) -> None:
        calibration = SensorCalibration(_camera=CameraData.from_K_mono('camera', 2, 3, [1, 0, 1, 0, 1, 1, 0, 0, 1], [0] * 4),
                                        T_OPT_to_FLU=np.eye(4))
        self.assertIsNone(calibration.T_O_to_OPT)
        self.assertIsNone(calibration.T_base_lidar)
        self.assertIsNone(calibration._depth_camera)
        self.assertIsNone(calibration.T_FLU_to_GTF)

    def test_camera_pose_composes_the_extrinsic_onto_odometry(self) -> None:
        """Right-multiplied, so a rotated odometry pose moves the camera offset with it."""
        camera = CameraData.from_K_mono('camera', 2, 3, [1, 0, 1, 0, 1, 1, 0, 0, 1], [0] * 4)
        T_O_to_OPT = np.eye(4)
        T_O_to_OPT[:3, 3] = [1.0, 0.0, 0.0]
        odom = np.array([[0.0, -1.0, 0.0, 5.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        pose = SensorCalibration(_camera=camera, T_OPT_to_FLU=np.eye(4), T_O_to_OPT=T_O_to_OPT).camera_pose(odom)
        np.testing.assert_array_equal(pose[:3, 3], [5.0, 1.0, 0.0])
        np.testing.assert_array_equal(pose[:3, :3], odom[:3, :3])

    def test_camera_pose_is_the_odometry_pose_without_an_extrinsic(self) -> None:
        """A dataset whose odometry already poses the camera has no extrinsic to apply."""
        camera = CameraData.from_K_mono('camera', 2, 3, [1, 0, 1, 0, 1, 1, 0, 0, 1], [0] * 4)
        odom = 3 * np.eye(4)
        pose = SensorCalibration(_camera=camera, T_OPT_to_FLU=np.eye(4)).camera_pose(odom)
        np.testing.assert_array_equal(pose, odom)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestGroundTruthInFlu(unittest.TestCase):
    """Ground truth describing another frame (GTF) is moved onto the FLU frame the algorithm's poses describe."""

    CAMERA: CameraData = CameraData.from_K_mono('camera', 2, 3, [1, 0, 1, 0, 1, 1, 0, 0, 1], [0] * 4)

    @staticmethod
    def path() -> PathData:
        """Two ground-truth poses: identity at the origin, and a 90 deg yaw at (1, 2, 3)."""
        return PathData('vicon', [Decimal('1.5'), Decimal('2.5')], np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]),
                        np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)]]), CoordinateFrame.FLU)

    def test_without_a_ground_truth_frame_the_path_is_untouched(self) -> None:
        """When ground truth already describes the FLU frame, the very same path comes back, values not converted."""
        gt: PathData = self.path()
        positions, orientations = gt.positions, gt.orientations
        out: PathData = SensorCalibration(_camera=self.CAMERA, T_OPT_to_FLU=np.eye(4)).ground_truth_in_flu(gt)
        self.assertIs(out, gt)
        self.assertIs(out.positions, positions)
        self.assertIs(out.orientations, orientations)

    def test_each_pose_is_right_multiplied_by_the_inverse(self) -> None:
        """A pose of the GTF becomes the FLU frame's: H_GTF @ inv(T_FLU_to_GTF), rotation and translation both."""
        T_FLU_to_GTF: np.ndarray = np.eye(4)
        T_FLU_to_GTF[:3, :3] = R.from_euler('zx', [30.0, 10.0], degrees=True).as_matrix()
        T_FLU_to_GTF[:3, 3] = [0.1, -0.2, 0.3]
        gt: PathData = self.path()
        poses_before: list = [np.eye(4), np.eye(4)]
        poses_before[1][:3, :3] = R.from_euler('z', 90.0, degrees=True).as_matrix()
        poses_before[1][:3, 3] = [1.0, 2.0, 3.0]
        out: PathData = SensorCalibration(_camera=self.CAMERA, T_OPT_to_FLU=np.eye(4),
                                          T_FLU_to_GTF=T_FLU_to_GTF).ground_truth_in_flu(gt)
        self.assertIs(out, gt)
        for i, H in enumerate(poses_before):
            expected: np.ndarray = H @ np.linalg.inv(T_FLU_to_GTF)
            np.testing.assert_allclose(np.array(out.positions[i], dtype=float), expected[:3, 3], atol=1e-12)
            np.testing.assert_allclose(R.from_quat(np.array(out.orientations[i], dtype=float)).as_matrix(),
                                       expected[:3, :3], atol=1e-12)
        np.testing.assert_array_equal(out.timestamps, [Decimal('1.5'), Decimal('2.5')])


if __name__ == "__main__":
    unittest.main()
