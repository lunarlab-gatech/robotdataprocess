from __future__ import annotations

import cv2
from .Data import ROSMsgLibType
import decimal
from decimal import Decimal
from enum import Enum
from .ImageData.ImageData import ImageData
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from numpy.typing import NDArray
from pathlib import Path
from ..ros.Ros2BagWrapper import Ros2BagWrapper
from rosbags.rosbag1 import Reader as Reader1
from rosbags.rosbag2 import Reader as Reader2
from rosbags.typesys import Stores, get_typestore
from .SequentialData.SequentialData import SequentialData
from typeguard import typechecked
from typing import Any, Callable, List, Optional, Tuple, Type, Union
from ..utils.ModuleImporter import ModuleImporter
import yaml


@typechecked
class CameraData(SequentialData):
    """
    Camera calibration data that can be published as ``sensor_msgs/CameraInfo``
    ROS messages.

    Attributes:
        width: Image width in pixels.
        height: Image height in pixels.
        distortion_model: The distortion model used for this camera.
        camera_model: The camera projection model used for this camera.
        timeshift_cam_imu: Time offset between camera and IMU clocks, in
            seconds, such that ``t_imu = t_cam + timeshift_cam_imu``.
        K: 3x3 camera intrinsic matrix (row-major).
        D: Distortion coefficients array (length depends on model).
        R: 3x3 rectification matrix (row-major).
        P: 3x4 projection matrix (row-major).
    """

    class DistortionModel(Enum):
        """
        Enum for supported camera distortion models.

        Attributes:
            RADIAL_TANGENTIAL: Radial and tangential distortion model,
                corresponding to ``"plumb_bob"`` in ROS and Kalibr's 
                ``"radial-tangential"``.
            EQUIDISTANT: Equidistant (fisheye) distortion model, 
                corresponding to Kalibr's ``"equidistant"``.
        """

        RADIAL_TANGENTIAL = 0
        EQUIDISTANT = 1

        @staticmethod
        def to_ros_str(model: CameraData.DistortionModel) -> str:
            """
            Convert a DistortionModel enum value to its ROS string representation.

            Args:
                model: The distortion model to convert.

            Returns:
                The ROS distortion model string.

            Raises:
                NotImplementedError: If ``model`` has no ROS string mapping.
            """

            if model == CameraData.DistortionModel.RADIAL_TANGENTIAL:
                return "plumb_bob"
            else:
                raise NotImplementedError(
                    f"CameraData.DistortionModel.{model} has no ROS string mapping!")

        @classmethod
        def from_ros_str(cls, model_str: str) -> CameraData.DistortionModel:
            """
            Convert a ROS distortion model string to a DistortionModel enum value.

            Args:
                model_str: The ROS distortion model string (e.g. ``"plumb_bob"``).

            Returns:
                The corresponding DistortionModel enum value.

            Raises:
                NotImplementedError: If ``model_str`` is not a recognised ROS
                    distortion model string.
            """

            if model_str == "plumb_bob":
                return cls.RADIAL_TANGENTIAL
            else:
                raise NotImplementedError(
                    f"ROS distortion model string '{model_str}' is not supported!")

        @classmethod
        def from_kalibr_str(cls, model_str: str) -> CameraData.DistortionModel:
            """
            Convert a kalibr distortion model string to a DistortionModel enum value.

            Args:
                model_str: The kalibr distortion model string
                    (e.g. ``"radial-tangential"``).

            Returns:
                The corresponding DistortionModel enum value.

            Raises:
                NotImplementedError: If ``model_str`` is not a recognised kalibr
                    distortion model string.
            """

            model_str_canon = model_str.lower().replace('_', '-') 
            if model_str_canon == 'radial-tangential':
                return cls.RADIAL_TANGENTIAL
            elif model_str_canon == 'equidistant':
                return cls.EQUIDISTANT
            else:
                raise NotImplementedError(
                    f"kalibr distortion model string '{model_str}' is not supported!")

    class CameraModel(Enum):
        """
        Enum for supported camera projection models.

        Attributes:
            PINHOLE: Standard pinhole camera model.
        """

        PINHOLE = 0

        @classmethod
        def from_kalibr_str(cls, model_str: str) -> CameraData.CameraModel:
            """
            Convert a kalibr camera model string to a CameraModel enum value.

            Args:
                model_str: The kalibr camera model string (e.g. ``"pinhole"``).

            Returns:
                The corresponding CameraModel enum value.

            Raises:
                NotImplementedError: If ``model_str`` is not a recognised kalibr
                    camera model string.
            """

            if model_str.lower() == 'pinhole':
                return cls.PINHOLE
            else:
                raise NotImplementedError(
                    f"kalibr camera model string '{model_str}' is not supported!")

    width: int
    height: int
    distortion_model: CameraData.DistortionModel
    camera_model: CameraData.CameraModel
    timeshift_cam_imu: float  # t_imu = t_cam + timeshift_cam_imu
    K: NDArray  # shape (3, 3) - Intrinstics of the current imagery
    D: NDArray  # shape (N,) - Current distortion parameters
    R: NDArray  # shape (3, 3) - Current Rectification matrix that aligns the two stereo image cameras
    P: NDArray  # shape (3, 4) - Intrinsics of the processed imagery (regardless of current imagery)

    def __init__(self, frame_id: str, width: int, height: int,
                 distortion_model: CameraData.DistortionModel,
                 camera_model: CameraData.CameraModel,
                 timeshift_cam_imu: float,
                 K: Union[NDArray, list],
                 D: Union[NDArray, list],
                 R: Union[NDArray, list],
                 P: Union[NDArray, list]):

        super().__init__(frame_id, [Decimal('0')])
        self.width = width
        self.height = height
        self.distortion_model = distortion_model
        self.camera_model = camera_model
        self.timeshift_cam_imu = timeshift_cam_imu
        self.K = np.array(K, dtype=np.float64).reshape(3, 3)
        self.D = np.array(D, dtype=np.float64).flatten()
        self.R = np.array(R, dtype=np.float64).reshape(3, 3)
        self.P = np.array(P, dtype=np.float64).reshape(3, 4)

        if self.width <= 0:
            raise ValueError(f"width must be positive, got {self.width}")
        if self.height <= 0:
            raise ValueError(f"height must be positive, got {self.height}")

    def _invalidate_cache(self):
        """ Hook for subclasses to clear cached data after mutations. CameraData adds no caches of its own. """
        super()._invalidate_cache()

    def __eq__(self, other) -> bool:
        parent_result = super().__eq__(other)
        if parent_result is not True:
            return parent_result
        if self.width != other.width or self.height != other.height:
            print(f"  [__eq__] width/height: ({self.width}, {self.height}) != ({other.width}, {other.height})")
            return False
        if self.distortion_model != other.distortion_model:
            print(f"  [__eq__] distortion_model: {self.distortion_model} != {other.distortion_model}")
            return False
        if self.camera_model != other.camera_model:
            print(f"  [__eq__] camera_model: {self.camera_model} != {other.camera_model}")
            return False
        if self.timeshift_cam_imu != other.timeshift_cam_imu:
            print(f"  [__eq__] timeshift_cam_imu: {self.timeshift_cam_imu} != {other.timeshift_cam_imu}")
            return False
        if not np.array_equal(self.K, other.K):
            print(f"  [__eq__] K not equal")
            return False
        if not np.array_equal(self.D, other.D):
            print(f"  [__eq__] D not equal")
            return False
        if not np.array_equal(self.R, other.R):
            print(f"  [__eq__] R not equal")
            return False
        if not np.array_equal(self.P, other.P):
            print(f"  [__eq__] P not equal")
            return False
        return True

    @property
    def fx(self) -> float:
        """ Focal length in x (pixels), ``K[0, 0]``. """
        return self.K[0, 0]

    @property
    def fy(self) -> float:
        """ Focal length in y (pixels), ``K[1, 1]``. """
        return self.K[1, 1]

    @property
    def cx(self) -> float:
        """ Principal point x coordinate (pixels), ``K[0, 2]``. """
        return self.K[0, 2]

    @property
    def cy(self) -> float:
        """ Principal point y coordinate (pixels), ``K[1, 2]``. """
        return self.K[1, 2]

    def get_R(self) -> NDArray:
        """
        Returns a copy of this camera's rectification matrix ``R``.

        Useful for saving off the pre-rectification value before
        ``ImageDataOnDisk.undistort_imagery_stereo`` resets ``R`` to identity.
        """
        return self.R.copy()

    # =========================================================================
    # ========================= Manipulation Methods ==========================
    # =========================================================================

    def sync_to_ImageData(self, image_data: ImageData) -> None:
        """
        Set this object's timestamps to exactly match those of ``image_data``.

        This ensures that CameraInfo messages are published at the same times
        as their corresponding Image messages.

        Args:
            image_data: The ImageData whose timestamps to copy.
        """
        self.timestamps = np.array(image_data.timestamps)

    # =========================================================================
    # =========================== Helper Methods ==============================
    # =========================================================================

    @staticmethod
    def _load_kalibr_cam(data: dict, cam_name: str) -> Tuple[
            NDArray, NDArray, int, int, 'CameraData.DistortionModel', 'CameraData.CameraModel', float]:
        """
        Parse a single camera's entry from an already-loaded kalibr YAML dict.

        Args:
            data: The parsed kalibr YAML contents.
            cam_name: Camera key within ``data`` (e.g. ``"cam0"``).

        Returns:
            Tuple of ``(K, D, width, height, distortion_model, camera_model,
            timeshift_cam_imu)``.

        Raises:
            KeyError: If ``cam_name`` is not present in ``data``.
            NotImplementedError: If the distortion model or camera model is
                not supported.
        """

        if cam_name not in data:
            raise KeyError(f"Camera '{cam_name}' not found in kalibr YAML.")

        cam = data[cam_name]

        fu, fv, cu, cv = cam['intrinsics']
        width, height = cam['resolution']
        D = np.array(cam['distortion_coeffs'], dtype=np.float64)

        distortion_model = CameraData.DistortionModel.from_kalibr_str(cam['distortion_model'])
        camera_model = CameraData.CameraModel.from_kalibr_str(cam['camera_model'])
        timeshift_cam_imu = float(cam.get('timeshift_cam_imu', 0.0))

        K = np.array([[fu, 0.0, cu],
                      [0.0, fv, cv],
                      [0.0, 0.0, 1.0]], dtype=np.float64)

        return K, D, int(width), int(height), distortion_model, camera_model, timeshift_cam_imu


    @staticmethod
    def _compute_undistorted_K_mono(K: NDArray, D: NDArray, R: NDArray, size_cv2: Tuple,
                               distortion_model: CameraData.DistortionModel, alpha: float) -> NDArray:
        """
        Compute the target (undistorted) camera matrix for a single camera,
        i.e. the ``new_K`` that ``cv2.initUndistortRectifyMap``/
        ``cv2.fisheye.initUndistortRectifyMap`` should undistort/rectify into.

        Args:
            K: The camera's 3x3 intrinsic matrix.
            D: The camera's distortion coefficients.
            R: The 3x3 rectification rotation that will be applied (identity
                for mono).
            size_cv2: ``(width, height)`` of the imagery.
            distortion_model: The distortion model of the camera.
            alpha: Free scaling parameter for RADIAL_TANGENTIAL cameras,
                forwarded to ``cv2.getOptimalNewCameraMatrix``. ``0`` crops to
                valid pixels only (no black borders); ``1`` retains all source
                pixels. Used as the ``balance`` parameter for EQUIDISTANT
                cameras, with the same interpretation.

        Returns:
            The target 3x3 camera matrix.

        Raises:
            NotImplementedError: If ``distortion_model`` is not supported.
        """

        if distortion_model == CameraData.DistortionModel.RADIAL_TANGENTIAL:
            new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, size_cv2, alpha, size_cv2)
            return new_K
        elif distortion_model == CameraData.DistortionModel.EQUIDISTANT:
            return cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                K, D.reshape(4, 1), size_cv2, R, balance=alpha)
        else:
            raise NotImplementedError(
                f"Undistortion does not support distortion model {distortion_model}.")

    # =========================================================================
    # ============================ Class Methods ==============================
    # =========================================================================

    @classmethod
    def from_user_mono(cls, frame_id: str, width: int, height: int,
                       fx: float, fy: float, cx: float, cy: float,
                       distortion_model: Union[CameraData.DistortionModel, None] = None,
                       camera_model: Union[CameraData.CameraModel, None] = None,
                       timeshift_cam_imu: float = 0.0,
                       D: Union[NDArray, list, None] = None,
                       alpha: float = 0.0) -> CameraData:
        """
        Create a CameraData instance for a monocular camera from individual
        calibration parameters.

        R is fixed to the identity matrix (no stereo rectification). P's
        intrinsic part is the target undistorted camera matrix, computed
        ahead of time via ``cv2.getOptimalNewCameraMatrix``/
        ``cv2.fisheye.estimateNewCameraMatrixForUndistortRectify``; its
        fourth column is zero. ``ImageDataOnDisk.undistort_imagery_mono``
        later uses ``P`` directly to undistort imagery.

        Args:
            frame_id: The camera's optical frame ID.
            width: Image width in pixels.
            height: Image height in pixels.
            fx: Focal length in x (pixels).
            fy: Focal length in y (pixels).
            cx: Principal point x coordinate (pixels).
            cy: Principal point y coordinate (pixels).
            distortion_model: The distortion model. Defaults to
                ``DistortionModel.RADIAL_TANGENTIAL``.
            camera_model: The camera projection model. Defaults to
                ``CameraModel.PINHOLE``.
            timeshift_cam_imu: Time offset between camera and IMU clocks, in
                seconds, such that ``t_imu = t_cam + timeshift_cam_imu``.
                Defaults to 0.
            D: Distortion coefficients. Defaults to all-zeros (5 coefficients
                for ``RADIAL_TANGENTIAL``).
            alpha: Free scaling parameter used to compute ``P``. ``0`` crops
                to valid pixels only (no black borders); ``1`` retains all
                source pixels. See ``_compute_undistorted_K`` for details.

        Returns:
            CameraData: Instance populated with the provided calibration.
        """

        if distortion_model is None:
            distortion_model = CameraData.DistortionModel.RADIAL_TANGENTIAL

        if camera_model is None:
            camera_model = CameraData.CameraModel.PINHOLE

        K = np.array([[fx, 0.0, cx],
                      [0.0, fy, cy],
                      [0.0, 0.0, 1.0]], dtype=np.float64)

        if D is None:
            D = np.zeros(5, dtype=np.float64)
        D = np.array(D, dtype=np.float64).flatten()

        R = np.eye(3, dtype=np.float64)

        new_K = cls._compute_undistorted_K_mono(K, D, R, (width, height), distortion_model, alpha)
        P = np.zeros((3, 4), dtype=np.float64)
        P[:3, :3] = new_K

        return cls(frame_id=frame_id, width=width, height=height,
                   distortion_model=distortion_model, camera_model=camera_model,
                   timeshift_cam_imu=timeshift_cam_imu,
                   K=K, D=D, R=R, P=P)

    @classmethod
    def from_K_mono(cls, frame_id: str, width: Union[int, np.integer], height: Union[int, np.integer],
                    K: Union[NDArray, list], D: Union[NDArray, list]) -> CameraData:
        """
        Create a monocular CameraData from an intrinsic matrix, via ``from_user_mono`` with K's focal lengths and
        principal point (as floats), D, and the image size (as ints).

        Args:
            frame_id: The camera's optical frame ID.
            width: Image width in pixels.
            height: Image height in pixels.
            K: Intrinsic matrix, as a 3x3 array or a flat row-major 9-element list/array.
            D: Distortion coefficients (may be empty).
        Returns:
            CameraData: The camera model.
        Raises:
            ValueError: If K has skew or its last row is not [0, 0, 1], which CameraData cannot represent.
        """
        K_3x3: NDArray = np.array(K).reshape((3, 3))
        if K_3x3[0, 1] != 0 or K_3x3[1, 0] != 0 or K_3x3[2].tolist() != [0, 0, 1]:
            raise ValueError(f"K must have zero skew and a last row of [0, 0, 1], got {K_3x3.tolist()}")
        return cls.from_user_mono(frame_id, int(width), int(height), float(K_3x3[0, 0]), float(K_3x3[1, 1]),
                                  float(K_3x3[0, 2]), float(K_3x3[1, 2]), D=np.array(D))

    @classmethod
    def from_Unreal_Engine_CameraActor(cls, frame_id: str, width: int, height: int,
                                       horizontal_fov_deg: float) -> CameraData:
        """
        Create a monocular pinhole camera matching an Unreal Engine CameraActor's render, assuming its Projection
        Mode is Perspective, its image has no distortion, and its Field of View is horizontal (Unreal's default
        axis constraint) spanning the full image width, with square pixels and the principal point at the center.

        Args:
            frame_id: The camera's optical frame ID.
            width: Rendered image width in pixels.
            height: Rendered image height in pixels.
            horizontal_fov_deg: The CameraActor's Field of View: the angle between the image's left and right
                edges, in degrees.
        Returns:
            CameraData: Instance with focal length ``(width / 2) / tan(horizontal_fov_deg / 2)`` and zero distortion.
        Raises:
            ValueError: If ``horizontal_fov_deg`` is not strictly between 0 and 180.
        """
        if not 0.0 < horizontal_fov_deg < 180.0:
            raise ValueError(f"horizontal_fov_deg must be strictly between 0 and 180, got {horizontal_fov_deg}")

        # An edge ray at half the FOV from the optical axis lands width / 2 pixels from the center
        focal: float = (width / 2.0) / float(np.tan(np.deg2rad(horizontal_fov_deg) / 2.0))
        return cls.from_user_mono(frame_id, width, height, fx=focal, fy=focal, cx=width / 2.0, cy=height / 2.0)

    @classmethod
    def from_kalibr_mono(cls, yaml_path: Union[str, Path], cam_name: str,
                        alpha: float = 0.0) -> CameraData:
        """
        Load a monocular camera calibration from a kalibr YAML file.

        The YAML entry for ``cam_name`` must contain:

        - ``intrinsics``: ``[fu, fv, cu, cv]``
        - ``distortion_coeffs``: distortion coefficient list
        - ``distortion_model``: e.g. ``"radial-tangential"``
        - ``camera_model``: must be ``"pinhole"``
        - ``resolution``: ``[width, height]``

        The YAML entry may optionally contain ``timeshift_cam_imu``, the time
        offset between camera and IMU clocks, in seconds, such that
        ``t_imu = t_cam + timeshift_cam_imu``. It defaults to 0 if not present.

        R is fixed to the identity matrix. P's intrinsic part is the target
        undistorted camera matrix, computed ahead of time via
        ``_compute_undistorted_K``; its fourth column is zero.
        ``ImageDataOnDisk.undistort_imagery_mono`` later uses ``P`` directly
        to undistort imagery.

        Args:
            yaml_path: Path to the kalibr YAML calibration file.
            cam_name: Camera key within the YAML (e.g. ``"cam0"``).
            alpha: Free scaling parameter used to compute ``P``. ``0`` crops
                to valid pixels only (no black borders); ``1`` retains all
                source pixels. See ``_compute_undistorted_K`` for details.

        Returns:
            CameraData: Instance populated with the loaded calibration.

        Raises:
            KeyError: If ``cam_name`` is not present in the YAML.
            NotImplementedError: If the distortion model or camera model is
                not supported.
        """

        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)

        K, D, width, height, distortion_model, camera_model, timeshift_cam_imu = cls._load_kalibr_cam(data, cam_name)

        R = np.eye(3, dtype=np.float64)
        new_K = cls._compute_undistorted_K_mono(K, D, R, (width, height), distortion_model, alpha)
        P = np.zeros((3, 4), dtype=np.float64)
        P[:3, :3] = new_K

        return cls(frame_id=cam_name, width=width, height=height,
                   distortion_model=distortion_model, camera_model=camera_model,
                   timeshift_cam_imu=timeshift_cam_imu,
                   K=K, D=D, R=R, P=P)

    @classmethod
    def from_kalibr_stereo(cls, yaml_path: Union[str, Path], cam_left_name: str = 'cam0',
                           cam_right_name: str = 'cam1', alpha: float = 0.0) -> Tuple[CameraData, CameraData]:
        """
        Load a stereo camera pair calibration from a kalibr YAML file, with
        stereo rectification applied.

        ``cam_left_name`` and ``cam_right_name`` entries are parsed the same
        way as in ``from_kalibr_mono``. The extrinsic transform between the
        two cameras is read from the ``cam_right_name`` entry's ``T_cn_cnm1``
        key (kalibr's standard "this camera from the previous camera in the
        chain" 4x4 homogeneous transform), and used to compute the
        rectifying rotations (``R``) and projection matrices (``P``) for
        both cameras via
        ``cv2.stereoRectify`` (or ``cv2.fisheye.stereoRectify`` for
        ``EQUIDISTANT`` cameras). ``K`` and ``D`` are left as the original,
        unrectified calibration; ``undistort_imagery_stereo`` uses the
        resulting ``R``/``P`` to actually rectify and undistort images.

        Args:
            yaml_path: Path to the kalibr YAML calibration file.
            cam_left_name: Left camera key within the YAML. Defaults to ``"cam0"``.
            cam_right_name: Right camera key within the YAML. Defaults to ``"cam1"``.
            alpha: Free scaling parameter forwarded to ``cv2.stereoRectify``
                (or used as ``balance`` for ``cv2.fisheye.stereoRectify``).
                ``0`` crops to valid pixels only; ``1`` retains all source
                pixels.

        Returns:
            Tuple of ``(CameraData for cam_left_name, CameraData for cam_right_name)``.

        Raises:
            KeyError: If ``cam_left_name``/``cam_right_name`` or
                ``cam_right_name``'s ``T_cn_cnm1`` entry is not present in
                the YAML.
            NotImplementedError: If the distortion model or camera model is
                not supported, or the two cameras don't share a distortion
                model.
        """

        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)

        K_left, D_left, width_left, height_left, distortion_model_left, camera_model_left, timeshift_cam_imu_left = \
            cls._load_kalibr_cam(data, cam_left_name)
        K_right, D_right, width_right, height_right, distortion_model_right, camera_model_right, timeshift_cam_imu_right = \
            cls._load_kalibr_cam(data, cam_right_name)

        if distortion_model_left != distortion_model_right:
            raise NotImplementedError(
                "from_kalibr_stereo() requires both cameras to share a distortion model, "
                f"got {distortion_model_left} and {distortion_model_right}.")
        if camera_model_left != camera_model_right:
            raise NotImplementedError(
                "from_kalibr_stereo() requires both cameras to share a camera model, "
                f"got {camera_model_left} and {camera_model_right}.")
        if width_left != width_right or height_left != height_right:
            raise ValueError(
                f"from_kalibr_stereo() requires both cameras to share a resolution, "
                f"got {width_left}x{height_left} and {width_right}x{height_right}.")

        if 'T_cn_cnm1' in data[cam_right_name]:
            T_right_left = np.array(data[cam_right_name]['T_cn_cnm1'], dtype=np.float64).reshape(4, 4)
        elif 'T_cn_cnm1' in data[cam_left_name]:
            T_left_right = np.array(data[cam_left_name]['T_cn_cnm1'], dtype=np.float64).reshape(4, 4)
            T_right_left = np.linalg.inv(T_left_right)
        else:
            raise KeyError(
                f"'T_cn_cnm1' not found in '{cam_right_name}' or '{cam_left_name}' entry of {yaml_path}.")

        R_extrinsic = T_right_left[:3, :3]
        t_extrinsic = T_right_left[:3, 3]
        size_cv2: Tuple = (width_left, height_left)

        if distortion_model_left == CameraData.DistortionModel.RADIAL_TANGENTIAL:
            R_left, R_right, P_left, P_right, _, _, _ = cv2.stereoRectify(
                K_left, D_left, K_right, D_right, size_cv2, R_extrinsic, t_extrinsic, alpha=alpha)
        elif distortion_model_left == CameraData.DistortionModel.EQUIDISTANT:
            R_left, R_right, P_left, P_right, _ = cv2.fisheye.stereoRectify(
                K_left, D_left.reshape(4, 1), K_right, D_right.reshape(4, 1), size_cv2,
                R_extrinsic, t_extrinsic, flags=cv2.CALIB_ZERO_DISPARITY, balance=alpha)
        else:
            raise NotImplementedError(
                f"from_kalibr_stereo() does not support distortion model {distortion_model_left}.")

        cam_left = cls(frame_id=cam_left_name, width=width_left, height=height_left,
                       distortion_model=distortion_model_left, camera_model=camera_model_left,
                       timeshift_cam_imu=timeshift_cam_imu_left,
                       K=K_left, D=D_left, R=R_left, P=P_left)
        cam_right = cls(frame_id=cam_right_name, width=width_right, height=height_right,
                        distortion_model=distortion_model_right, camera_model=camera_model_right,
                        timeshift_cam_imu=timeshift_cam_imu_right,
                        K=K_right, D=D_right, R=R_right, P=P_right)
        return cam_left, cam_right

    @classmethod
    def from_ros1_bag(cls, bag_path: Union[Path, str], camera_info_topic: str,
                      camera_model: Union[CameraData.CameraModel, None] = None,
                      timeshift_cam_imu: float = 0.0) -> CameraData:
        """
        Load a CameraData instance from a ``sensor_msgs/CameraInfo`` topic in a
        ROS1 ``.bag`` file.

        Only the first message on ``camera_info_topic`` is read; camera
        calibration is assumed to be static across the bag.
        ``sensor_msgs/CameraInfo`` does not carry a camera projection model or
        a camera-IMU time offset, so both must be supplied by the caller.

        Args:
            bag_path: Path to the ``.bag`` file.
            camera_info_topic: Topic name of the ``sensor_msgs/CameraInfo``
                stream.
            camera_model: The camera projection model. Defaults to
                ``CameraModel.PINHOLE``.
            timeshift_cam_imu: Time offset between camera and IMU clocks, in
                seconds, such that ``t_imu = t_cam + timeshift_cam_imu``.
                Defaults to 0.

        Returns:
            CameraData: Instance populated with the calibration from the first
            message.

        Raises:
            ValueError: If ``camera_info_topic`` is not present in the bag or
                the bag contains no messages on that topic.
            NotImplementedError: If the distortion model in the message is not
                supported.
        """
        return cls._from_bag(bag_path, camera_info_topic, camera_model, timeshift_cam_imu, Reader1,
                             get_typestore(Stores.ROS1_NOETIC).deserialize_ros1, ('K', 'D', 'R', 'P'))

    @classmethod
    def from_ros2_bag(cls, bag_path: Union[Path, str], camera_info_topic: str,
                      camera_model: Union[CameraData.CameraModel, None] = None,
                      timeshift_cam_imu: float = 0.0) -> CameraData:
        """
        Load a CameraData instance from a ``sensor_msgs/msg/CameraInfo`` topic
        in a ROS2 bag, in the same way as ``from_ros1_bag``: only the first
        message is read, and the camera projection model and camera-IMU time
        offset must be supplied by the caller.

        Args:
            bag_path: Path to the ROS2 bag directory.
            camera_info_topic: Topic name of the ``sensor_msgs/msg/CameraInfo``
                stream.
            camera_model: The camera projection model. Defaults to
                ``CameraModel.PINHOLE``.
            timeshift_cam_imu: Time offset between camera and IMU clocks, in
                seconds, such that ``t_imu = t_cam + timeshift_cam_imu``.
                Defaults to 0.

        Returns:
            CameraData: Instance populated with the calibration from the first
            message.

        Raises:
            ValueError: If ``camera_info_topic`` is not present in the bag or
                the bag contains no messages on that topic.
            NotImplementedError: If the distortion model in the message is not
                supported.
        """
        typestore = Ros2BagWrapper(bag_path, None).get_typestore()
        return cls._from_bag(bag_path, camera_info_topic, camera_model, timeshift_cam_imu, Reader2,
                             typestore.deserialize_cdr, ('k', 'd', 'r', 'p'))

    @classmethod
    def _from_bag(cls, bag_path: Union[Path, str], camera_info_topic: str,
                  camera_model: Union[CameraData.CameraModel, None], timeshift_cam_imu: float,
                  reader_cls: Union[Type[Reader1], Type[Reader2]], deserialize: Callable,
                  matrix_field_names: Tuple[str, str, str, str]) -> CameraData:
        """
        Load a CameraData instance from the first ``CameraInfo`` message on a
        topic in a ROS1 or ROS2 bag.

        Args:
            bag_path: Path to the bag.
            camera_info_topic: Topic name of the ``CameraInfo`` stream.
            camera_model: The camera projection model. Defaults to
                ``CameraModel.PINHOLE``.
            timeshift_cam_imu: Time offset between camera and IMU clocks, in
                seconds, such that ``t_imu = t_cam + timeshift_cam_imu``.
            reader_cls: rosbags reader class for the bag format.
            deserialize: Typestore method that deserializes a raw message for
                the bag format.
            matrix_field_names: Message field names of ``(K, D, R, P)``, which
                are uppercase in ROS1 and lowercase in ROS2.

        Returns:
            CameraData: Instance populated with the calibration from the first
            message.

        Raises:
            ValueError: If ``camera_info_topic`` is not present in the bag or
                the bag contains no messages on that topic.
            NotImplementedError: If the distortion model in the message is not
                supported.
        """
        with reader_cls(Path(bag_path)) as reader:
            conns = [c for c in reader.connections if c.topic == camera_info_topic]
            if not conns:
                raise ValueError(
                    f"Topic {camera_info_topic!r} not found in bag {bag_path}.")
            conn = conns[0]

            msg = None
            for _, _, rawdata in reader.messages(connections=conns):
                msg = deserialize(rawdata, conn.msgtype)
                break

            if msg is None:
                raise ValueError(
                    f"No messages found on topic {camera_info_topic!r} in bag {bag_path}.")

        return cls.from_camera_info_msg(msg, camera_model, timeshift_cam_imu, matrix_field_names)

    @classmethod
    def from_camera_info_msg(cls, msg: Any, camera_model: Union[CameraData.CameraModel, None] = None,
                             timeshift_cam_imu: float = 0.0,
                             matrix_field_names: Tuple[str, str, str, str] = ('k', 'd', 'r', 'p')) -> CameraData:
        """
        Creates a CameraData instance from one ``sensor_msgs/CameraInfo`` message (rclpy, rospy or rosbags).

        Args:
            msg: The CameraInfo message.
            camera_model: The camera projection model. Defaults to ``CameraModel.PINHOLE``.
            timeshift_cam_imu: Time offset between camera and IMU clocks, in seconds, such that
                ``t_imu = t_cam + timeshift_cam_imu``.
            matrix_field_names: Message field names of ``(K, D, R, P)``: lowercase in ROS2, uppercase in ROS1.
        Returns:
            CameraData: Instance populated with the message's calibration.
        Raises:
            NotImplementedError: If the distortion model in the message is not supported.
        """
        if camera_model is None:
            camera_model = CameraData.CameraModel.PINHOLE

        K_field, D_field, R_field, P_field = matrix_field_names
        return cls(frame_id=msg.header.frame_id, width=int(msg.width), height=int(msg.height),
                   distortion_model=CameraData.DistortionModel.from_ros_str(msg.distortion_model),
                   camera_model=camera_model, timeshift_cam_imu=timeshift_cam_imu,
                   K=np.array(getattr(msg, K_field), dtype=np.float64).reshape(3, 3),
                   D=np.array(getattr(msg, D_field), dtype=np.float64).flatten(),
                   R=np.array(getattr(msg, R_field), dtype=np.float64).reshape(3, 3),
                   P=np.array(getattr(msg, P_field), dtype=np.float64).reshape(3, 4))

    # =========================================================================
    # ============================ Visualization ==============================
    # =========================================================================

    def visualize_FOV(self, depth: float = 5.0,
                      lidar_v_fov: Optional[Tuple[float, float]] = None,
                      testing: bool = False) -> None:
        """
        Visualize the camera field of view (FOV) as a 3D frustum, with an
        optional LiDAR FOV overlay.

        The camera is assumed to point along the +Z axis (standard optical
        convention), with X pointing right and Y pointing down. The frustum
        is derived from the intrinsic matrix ``K`` and the image dimensions.

        The optional LiDAR overlay assumes a full 360-degree horizontal FOV
        centred at the same origin, with a user-specified vertical angular
        range measured from the horizontal plane (positive angles are above
        the plane, negative angles are below).

        Args:
            depth: Depth in metres at which to draw the far face of the
                camera frustum and the LiDAR FOV rings.
            lidar_v_fov: If provided, a ``(min_deg, max_deg)`` tuple giving
                the vertical angle range of the LiDAR sensor in degrees.
                The LiDAR is assumed to cover a full 360-degree horizontal
                FOV and is drawn in the same scene.
            testing: If ``True``, suppresses ``plt.show()`` (used in unit
                tests).
        """

        fx = self.K[0, 0]
        fy = self.K[1, 1]
        cx = self.K[0, 2]
        cy = self.K[1, 2]

        # Back-project the four image corners to 3D rays at the given depth.
        # Corner order: top-left, top-right, bottom-right, bottom-left.
        corners_px = np.array([
            [0,           0           ],
            [self.width,  0           ],
            [self.width,  self.height ],
            [0,           self.height ],
        ], dtype=np.float64)
        corners_3d = np.zeros((4, 3))
        corners_3d[:, 0] = (corners_px[:, 0] - cx) * depth / fx   # X (right)
        corners_3d[:, 1] = (corners_px[:, 1] - cy) * depth / fy   # Y (down)
        corners_3d[:, 2] = depth                                    # Z (forward)

        # Rotate so the optical axis (+Z camera) points along +Y world,
        # camera +X stays as world +X, and camera +Y maps to world -Z.
        R_cam_to_world = np.array([[1,  0,  0],
                                   [0,  0,  1],
                                   [0, -1,  0]], dtype=np.float64)
        corners_3d = (R_cam_to_world @ corners_3d.T).T

        origin = np.array([0.0, 0.0, 0.0])

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        # Draw the four frustum edges from the origin to each far corner.
        for c in corners_3d:
            ax.plot([origin[0], c[0]], [origin[1], c[1]], [origin[2], c[2]],
                    color='steelblue', linewidth=1.5)

        # Draw the far-face rectangle.
        far_face_loop = np.vstack([corners_3d, corners_3d[0]])
        ax.plot(far_face_loop[:, 0], far_face_loop[:, 1], far_face_loop[:, 2],
                color='steelblue', linewidth=1.5)

        # Shade the five frustum faces (four side triangles + far rectangle).
        side_faces = [
            [origin.tolist(), corners_3d[0].tolist(), corners_3d[1].tolist()],
            [origin.tolist(), corners_3d[1].tolist(), corners_3d[2].tolist()],
            [origin.tolist(), corners_3d[2].tolist(), corners_3d[3].tolist()],
            [origin.tolist(), corners_3d[3].tolist(), corners_3d[0].tolist()],
            corners_3d.tolist(),
        ]
        frustum_poly = Poly3DCollection(
            side_faces, alpha=0.12, facecolor='steelblue', edgecolor='none')
        ax.add_collection3d(frustum_poly)

        ax.scatter(*origin, color='steelblue', s=60, zorder=5)

        h_fov_deg = np.degrees(2.0 * np.arctan(self.width  / (2.0 * fx)))
        v_fov_deg = np.degrees(2.0 * np.arctan(self.height / (2.0 * fy)))

        # --- Optional LiDAR FOV overlay ---
        if lidar_v_fov is not None:
            v_min_rad = np.radians(lidar_v_fov[0])
            v_max_rad = np.radians(lidar_v_fov[1])

            # Radius and height of the ring at each vertical extreme.
            # Points are at constant Euclidean distance `depth` from the origin.
            r_min = depth * np.cos(v_min_rad)
            r_max = depth * np.cos(v_max_rad)
            z_min = depth * np.sin(v_min_rad)
            z_max = depth * np.sin(v_max_rad)

            theta = np.linspace(0.0, 2.0 * np.pi, 200)

            # Two horizontal rings at the vertical FOV boundaries.
            ax.plot(r_min * np.cos(theta), r_min * np.sin(theta),
                    np.full_like(theta, z_min),
                    color='tomato', linewidth=1.5)
            ax.plot(r_max * np.cos(theta), r_max * np.sin(theta),
                    np.full_like(theta, z_max),
                    color='tomato', linewidth=1.5)

            # Straight spokes connecting the two rings.
            n_spokes = 24
            for phi in np.linspace(0.0, 2.0 * np.pi, n_spokes, endpoint=False):
                ax.plot(
                    [r_min * np.cos(phi), r_max * np.cos(phi)],
                    [r_min * np.sin(phi), r_max * np.sin(phi)],
                    [z_min, z_max],
                    color='tomato', linewidth=0.8, alpha=0.5)

        # --- Labels and legend ---
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('Sensor Field of View')

        # Force equal scaling on all three axes by computing the max range across
        # all plotted data and applying it symmetrically around each axis centre.
        all_pts = np.vstack(corners_3d)
        if lidar_v_fov is not None:
            ring_pts = np.array([
                [depth * np.cos(v_min_rad), 0.0, depth * np.sin(v_min_rad)],
                [depth * np.cos(v_max_rad), 0.0, depth * np.sin(v_max_rad)],
            ])
            all_pts = np.vstack([all_pts, ring_pts])
        half_range = np.max(np.abs(all_pts)) * 1.05
        ax.set_xlim(-half_range, half_range)
        ax.set_ylim(-half_range, half_range)
        ax.set_zlim(-half_range, half_range)
        ax.set_box_aspect([1, 1, 1])

        legend_handles = [
            Line2D([0], [0], color='steelblue', linewidth=2,
                   label=f'Camera FOV  (H={h_fov_deg:.1f}°, V={v_fov_deg:.1f}°)')
        ]
        if lidar_v_fov is not None:
            legend_handles.append(
                Line2D([0], [0], color='tomato', linewidth=2,
                       label=(f'LiDAR FOV  (360° H, '
                              f'V=[{lidar_v_fov[0]:.1f}°, {lidar_v_fov[1]:.1f}°])')))
        ax.legend(handles=legend_handles, loc='upper left')

        if not testing:
            plt.show()

    # =========================================================================
    # =========================== Conversion to ROS ===========================
    # =========================================================================

    @staticmethod
    def get_ros_msg_type(lib_type: ROSMsgLibType) -> Any:
        """
        Return the ROS message type class for a CameraInfo message.

        Args:
            lib_type: Which ROS message library to use.

        Returns:
            The ROS message type class for ``sensor_msgs/CameraInfo``.

        Raises:
            NotImplementedError: If ``lib_type`` is not supported.
        """

        if lib_type == ROSMsgLibType.ROSBAGS:
            typestore = get_typestore(Stores.ROS2_HUMBLE)
            return typestore.types['sensor_msgs/msg/CameraInfo'].__msgtype__
        elif lib_type == ROSMsgLibType.RCLPY or lib_type == ROSMsgLibType.ROSPY:
            return ModuleImporter.get_module_attribute('sensor_msgs.msg', 'CameraInfo')
        else:
            raise NotImplementedError(
                f"Unsupported ROSMsgLibType {lib_type} for CameraData.get_ros_msg_type()!")

    def get_ros_msg(self, lib_type: ROSMsgLibType, i: int = 0):
        """
        Build a CameraInfo ROS message from this calibration data using the
        timestamp stored at index ``i``.

        Args:
            lib_type: Which ROS message library to use.
            i: Index into the timestamps array (default 0).

        Returns:
            A populated ``sensor_msgs/CameraInfo`` message object.

        Raises:
            NotImplementedError: If ``lib_type`` is not supported.
        """

        seconds = int(self.timestamps[i])
        nanoseconds = int((self.timestamps[i] - self.timestamps[i].to_integral_value(
            rounding=decimal.ROUND_DOWN)) * Decimal("1e9").to_integral_value(decimal.ROUND_HALF_EVEN))

        distortion_str = CameraData.DistortionModel.to_ros_str(self.distortion_model)

        if lib_type == ROSMsgLibType.ROSBAGS:
            typestore = get_typestore(Stores.ROS2_HUMBLE)
            CameraInfo = typestore.types['sensor_msgs/msg/CameraInfo']
            Header = typestore.types['std_msgs/msg/Header']
            Time = typestore.types['builtin_interfaces/msg/Time']
            RegionOfInterest = typestore.types['sensor_msgs/msg/RegionOfInterest']

            return CameraInfo(
                header=Header(
                    stamp=Time(sec=seconds, nanosec=nanoseconds),
                    frame_id=self.frame_id),
                height=self.height,
                width=self.width,
                distortion_model=distortion_str,
                d=self.D.copy(),
                k=self.K.flatten().copy(),
                r=self.R.flatten().copy(),
                p=self.P.flatten().copy(),
                binning_x=0,
                binning_y=0,
                roi=RegionOfInterest(
                    x_offset=0, y_offset=0,
                    height=0, width=0,
                    do_rectify=False))

        elif lib_type == ROSMsgLibType.RCLPY or lib_type == ROSMsgLibType.ROSPY:
            Header = ModuleImporter.get_module_attribute('std_msgs.msg', 'Header')
            CameraInfo = ModuleImporter.get_module_attribute('sensor_msgs.msg', 'CameraInfo')
            RegionOfInterest = ModuleImporter.get_module_attribute('sensor_msgs.msg', 'RegionOfInterest')

            msg = CameraInfo()
            msg.header = Header()
            msg.header.frame_id = self.frame_id

            if lib_type == ROSMsgLibType.RCLPY:
                Time = ModuleImporter.get_module_attribute('rclpy.time', 'Time')
                msg.header.stamp = Time(seconds=seconds, nanoseconds=nanoseconds).to_msg()
            else:
                rospy = ModuleImporter.get_module('rospy')
                msg.header.stamp = rospy.Time(secs=seconds, nsecs=nanoseconds)

            msg.height = self.height
            msg.width = self.width
            msg.distortion_model = distortion_str
            msg.binning_x = 0
            msg.binning_y = 0
            roi = RegionOfInterest()
            roi.x_offset = 0
            roi.y_offset = 0
            roi.height = 0
            roi.width = 0
            roi.do_rectify = False
            msg.roi = roi

            # ROS1 uses uppercase field names; ROS2 uses lowercase
            if lib_type == ROSMsgLibType.ROSPY:
                msg.D = self.D.tolist()
                msg.K = self.K.flatten().tolist()
                msg.R = self.R.flatten().tolist()
                msg.P = self.P.flatten().tolist()
            else:
                msg.d = self.D.tolist()
                msg.k = self.K.flatten().tolist()
                msg.r = self.R.flatten().tolist()
                msg.p = self.P.flatten().tolist()
            return msg

        else:
            raise NotImplementedError(
                f"Unsupported ROSMsgLibType {lib_type} for CameraData.get_ros_msg()!")

    # =========================================================================
    # ========================= Multi Data Methods =============================
    # =========================================================================

    @staticmethod
    def align_ImageData_and_CameraData_to_imu_ts(image_data: List[ImageData], camera_data: CameraData) -> None:
        """
        Shift a list of ImageData's timestamps onto the IMU clock using their
        shared CameraData's ``timeshift_cam_imu``, such that
        ``t_cam_new (t_imu) = t_cam + timeshift_cam_imu``.

        Modifies all objects in place: each ``ImageData.timestamps`` is
        shifted onto the IMU clock, and ``camera_data.timeshift_cam_imu`` is
        reset to 0, since the offset has now been resolved.

        Args:
            image_data: The ImageData instances whose timestamps to shift
                onto the IMU clock.
            camera_data: The CameraData providing the ``timeshift_cam_imu`` offset.
        """

        shift = Decimal(str(camera_data.timeshift_cam_imu))
        for data in image_data:
            data.timestamps = data.timestamps + shift
        camera_data.timeshift_cam_imu = 0.0

    @staticmethod
    def crop_to_matched(data1: CameraData, data2: CameraData, tolerance: Decimal) -> None:
        """
        Crop two CameraData objects in place so only mutually-matched
        entries remain.

        Args:
            data1: The first CameraData object, cropped in place.
            data2: The second CameraData object, cropped in place.
            tolerance: Maximum allowed absolute time difference between
                matched timestamps.

        Raises:
            NotImplementedError: Always; must be overridden with real logic.
        """
        raise NotImplementedError("This method needs to be overwritten by the child Data class!")
