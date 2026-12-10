import numpy as np
import os
from pathlib import Path
from robotdataprocess import CameraData, CoordinateFrame
from robotdataprocess.data_loading.Go2DataLoaderSLAM import Go2DataLoaderSLAM
from robotdataprocess.data_loading.SensorCalibration import CameraType
import tempfile
import unittest
from unittest.mock import patch
import yaml


def _rotation(R: np.ndarray) -> np.ndarray:
    """4x4 transform with the given rotation and no translation."""
    T: np.ndarray = np.eye(4)
    T[:3, :3] = R
    return T


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestGo2DataLoaderSLAM(unittest.TestCase):
    """Go2DataLoaderSLAM read from real Kalibr files on disk, checked against the transforms computed by hand."""

    # Camera <- IMU from a real Go2 Kalibr run (imucam1): rotation and translation both non-trivial
    T_CAM_IMU: np.ndarray = np.array([
        [-0.009723105212348648, -0.9999461282434189, -0.003633433091183469, -0.014211976250233316],
        [0.01996215127006129, 0.0034387787488525667, -0.9997948226098143, -0.01521646211412812],
        [0.9997534564789977, -0.009793641391992569, 0.01992764026633015, -0.35963729835541897],
        [0.0, 0.0, 0.0, 1.0]])
    GO2_T_BASE_IMU: np.ndarray = np.array([[1.0, 0.0, 0.0, -0.02557],
                                           [0.0, 1.0, 0.0, 0.0],
                                           [0.0, 0.0, 1.0, 0.04232],
                                           [0.0, 0.0, 0.0, 1.0]])
    CAMERA: CameraData = CameraData.from_K_mono('camera', 640, 480, [400.0, 0.0, 320.0, 0.0, 410.0, 240.0, 0.0, 0.0, 1.0],
                                                 [0.0] * 5)

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _kalibr_file(self, content: dict) -> str:
        """Write a Kalibr-style YAML and return its path."""
        path: Path = Path(self._tmp.name) / 'camchain-imucam.yaml'
        path.write_text(yaml.safe_dump(content))
        return str(path)

    def _go2_file(self) -> str:
        """A camchain-imucam file holding T_CAM_IMU under cam0."""
        return self._kalibr_file({'cam0': {'T_cam_imu': self.T_CAM_IMU.tolist()}})

    def test_go2_composes_the_imu_offset_onto_the_inverted_kalibr_extrinsic(self) -> None:
        """/Go2/odom poses base_link, so base <- camera is base <- IMU @ (camera <- IMU)^-1."""
        _, H_B_to_O = Go2DataLoaderSLAM.get_extrinsics(self._go2_file(), 'Go2')
        expected: np.ndarray = self.GO2_T_BASE_IMU @ np.linalg.inv(self.T_CAM_IMU)
        np.testing.assert_allclose(H_B_to_O.as_matrix(), expected, atol=1e-12)

        # The data tells the plausible mistakes apart: no offset, offset on the wrong side, wrong sign
        wrong_side: np.ndarray = np.linalg.inv(self.T_CAM_IMU) @ self.GO2_T_BASE_IMU
        wrong_sign: np.ndarray = np.linalg.inv(self.GO2_T_BASE_IMU) @ np.linalg.inv(self.T_CAM_IMU)
        for wrong in (np.linalg.inv(self.T_CAM_IMU), wrong_side, wrong_sign):
            self.assertFalse(np.allclose(expected, wrong, atol=1e-3))

    def test_robot_without_offset_is_the_inverted_kalibr_extrinsic(self) -> None:
        """Thunderstrike's odometry already poses its calibration's IMU frame, so only the inversion applies."""
        _, H_B_to_O = Go2DataLoaderSLAM.get_extrinsics(self._go2_file(), 'Thunderstrike')
        np.testing.assert_allclose(H_B_to_O.as_matrix(), np.linalg.inv(self.T_CAM_IMU), atol=1e-12)

    def test_non_flu_imu_axes_are_corrected_before_inverting(self) -> None:
        """An IMU with other axes is turned to FLU on the right of T_cam_imu, as AirMuseum does."""
        with patch.dict(Go2DataLoaderSLAM.NAME_TO_FRAME_MAP, {'FurBot': CoordinateFrame.FUR}), \
             patch.dict(Go2DataLoaderSLAM.BASE_TO_IMU_TRANSLATION, {'FurBot': np.zeros(3)}):
            _, H_B_to_O = Go2DataLoaderSLAM.get_extrinsics(self._go2_file(), 'FurBot')
        R_correct: np.ndarray = _rotation(CoordinateFrame.get_rotation(CoordinateFrame.FLU, CoordinateFrame.FUR))
        expected: np.ndarray = np.linalg.inv(self.T_CAM_IMU @ R_correct)
        np.testing.assert_allclose(H_B_to_O.as_matrix(), expected, atol=1e-12)

        # No correction, or get_rotation's arguments swapped, would give a different extrinsic
        R_swapped: np.ndarray = _rotation(CoordinateFrame.get_rotation(CoordinateFrame.FUR, CoordinateFrame.FLU))
        for wrong in (np.linalg.inv(self.T_CAM_IMU), np.linalg.inv(self.T_CAM_IMU @ R_swapped)):
            self.assertFalse(np.allclose(expected, wrong, atol=1e-3))

    def test_calibration_carries_the_driver_camera_and_both_extrinsics(self) -> None:
        """Depth shares the driver's camera model, and T_OPT_to_GTF is exactly the inverse extrinsic."""
        calibration = Go2DataLoaderSLAM.get_calibration(self._go2_file(), 'Go2', self.CAMERA)
        self.assertIs(calibration.get_cam_params(CameraType.RGB), self.CAMERA)
        self.assertIs(calibration.get_cam_params(CameraType.DEPTH), self.CAMERA)
        np.testing.assert_allclose(calibration.T_O_to_OPT,
                                   self.GO2_T_BASE_IMU @ np.linalg.inv(self.T_CAM_IMU), atol=1e-12)
        np.testing.assert_allclose(calibration.T_OPT_to_GTF,
                                   self.T_CAM_IMU @ np.linalg.inv(self.GO2_T_BASE_IMU), atol=1e-12)
        self.assertIsNone(calibration.T_base_lidar)

    def test_unknown_robot_is_rejected(self) -> None:
        """A robot with no known IMU axes or offset cannot be calibrated."""
        with self.assertRaises(KeyError):
            Go2DataLoaderSLAM.get_extrinsics(self._go2_file(), 'Spot')

    def test_malformed_file_is_rejected(self) -> None:
        """A missing camera, a missing transform, or a matrix that is not 4x4 stops the load."""
        cases: list = [
            ({'cam1': {'T_cam_imu': self.T_CAM_IMU.tolist()}}, KeyError),
            ({'cam0': {'T_cn_cnm1': self.T_CAM_IMU.tolist()}}, KeyError),
            ({'cam0': {'T_cam_imu': self.T_CAM_IMU[:3].tolist()}}, ValueError),
        ]
        for content, error in cases:
            with self.subTest(content=content), self.assertRaises(error):
                Go2DataLoaderSLAM.get_extrinsics(self._kalibr_file(content), 'Go2')


if __name__ == '__main__':
    unittest.main()
