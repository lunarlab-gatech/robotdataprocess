from __future__ import annotations

from ..utils.conversion_utils import col_to_dec_arr, dec_arr_to_float_arr
import copy
import csv
import cv2
from .Data import CoordinateFrame, TransformType
from .SequentialData.SequentialData import SequentialData
from decimal import Decimal
from evo.core import sync, metrics
from evo.core.trajectory import PoseTrajectory3D
from evo.core.units import Unit
import math
from ..utils.math_utils import (interpolate_poses, interpolate_positions, inverse_rotation, transform_to_xyz_quat,
                                xyz_quat_to_transform)
from ..utils.PathDataAlignResult import PathDataAlignResult, PoseRelationErrors, TrajErrorStatistics
from ..utils.vicon_utils import read_vicon_capture_times
from ..utils.VideoGenerator import VideoGenerator
from ..utils import visualization_utils
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import os
import pandas as pd
from pathlib import Path
from ..ros.Ros2BagWrapper import Ros2BagWrapper
from rosbags.rosbag2 import Reader as Reader2
from rosbags.typesys.store import Typestore
from scipy.spatial.transform import Rotation as R
import shutil
from typeguard import typechecked
from typing import Dict, Union, Tuple, List, Optional
import tqdm

@typechecked
class PathData(SequentialData):
    """
    Trajectory data with timestamped 3D positions and orientations.

    Extends SequentialData with spatial pose information. Serves as the base
    class for OdometryData and provides methods for frame conversion, trajectory
    alignment, error evaluation (APE/RPE via evo), and 2D/3D visualization.

    Attributes:
        positions: (N, 3) array of x, y, z positions in meters.
        orientations: (N, 4) array of quaternions in (x, y, z, w) order.
        frame: The coordinate frame convention of this data.
    """

    positions: np.ndarray # meters (x, y, z)
    orientations: np.ndarray # quaternions (x, y, z, w)
    frame: CoordinateFrame

    def __init__(self, frame_id: str, timestamps: Union[np.ndarray, List],
                 positions: Union[np.ndarray, List], orientations: Union[np.ndarray, List],
                 frame: CoordinateFrame):
        super().__init__(frame_id, timestamps)
        self.positions = col_to_dec_arr(positions)
        self.orientations = col_to_dec_arr(orientations)
        self.frame = frame

    def __eq__(self, other: PathData) -> bool:
        parent_result = super().__eq__(other)
        if parent_result is not True:
            return parent_result
        if not np.array_equal(self.positions, other.positions):
            if self.positions.shape != other.positions.shape:
                print(f"  [__eq__] positions shape: {self.positions.shape} != {other.positions.shape}")
            else:
                idx = next(i for i in range(len(self.positions)) if not np.array_equal(self.positions[i], other.positions[i]))
                print(f"  [__eq__] positions first diff at idx {idx}: {self.positions[idx]} != {other.positions[idx]}")
            return False
        if not np.array_equal(self.orientations, other.orientations):
            if self.orientations.shape != other.orientations.shape:
                print(f"  [__eq__] orientations shape: {self.orientations.shape} != {other.orientations.shape}")
            else:
                idx = next(i for i in range(len(self.orientations)) if not np.array_equal(self.orientations[i], other.orientations[i]))
                print(f"  [__eq__] orientations first diff at idx {idx}: {self.orientations[idx]} != {other.orientations[idx]}")
            return False
        if self.frame != other.frame:
            print(f"  [__eq__] frame: {self.frame} != {other.frame}")
            return False
        return True

    def _invalidate_cache(self):
        """ Hook for subclasses to clear cached data after mutations. PathData adds no caches of its own. """
        super()._invalidate_cache()

    # =========================================================================
    # ============================= Time Lookups ==============================
    # =========================================================================

    def _lookup(self, t: float, interp: Optional[bool], time_tol: Optional[float], causal: Optional[bool],
                with_orientation: bool) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Position (and orientation if requested) at ``t``, as robotdatapy's PoseData computes them: stored samples
        (copied, quaternion unnormalized) when not interpolating or when ``idx`` brackets t with one sample, else
        ``p0 + (p1-p0)*(t-t0)/(t1-t0)`` and a two-sample Slerp over the bracketing pair.

        Args:
            t: Query time in seconds.
            interp: Per-call override of the lookup params' ``interp``.
            time_tol: Per-call override of ``time_tol``.
            causal: Per-call override of ``causal``.
            with_orientation: Also compute the orientation.
        Returns:
            Tuple[np.ndarray, Optional[np.ndarray]]: (3,) position and (4,) xyzw quaternion (None if not requested).
        """
        params = self._resolve_lookup_params(interp, time_tol, causal)
        idx = self.idx(t, interp=params.interp, time_tol=params.time_tol, causal=params.causal)
        positions = self._get_float_array('positions')
        orientations = self._get_float_array('orientations')

        # A single sample (not interpolating, exact hit, or clamped at an end) is returned as stored
        if not params.interp:
            return positions[idx].copy(), orientations[idx].copy() if with_orientation else None
        if idx[0] == idx[1]:
            return positions[idx[0]].copy(), orientations[idx[0]].copy() if with_orientation else None

        # Interpolate within the bracketing pair, kept in idx order (reversed on duplicate times)
        pair_ts = self._get_float_array('timestamps')[idx]
        target = np.array([t], dtype=np.float64)
        if not with_orientation:
            return interpolate_positions(pair_ts, positions[idx], target, lerp_from_start=True)[0], None
        new_pos, new_quat = interpolate_poses(pair_ts, positions[idx], orientations[idx], target, lerp_from_start=True)
        return new_pos[0], new_quat[0]

    def position(self, t: float, interp: Optional[bool] = None, time_tol: Optional[float] = None,
                 causal: Optional[bool] = None) -> np.ndarray:
        """
        The position at ``t``; see ``_lookup``. On duplicate times equal to t this is nan (0/0).

        Args:
            t: Query time in seconds.
            interp: Per-call override of the lookup params' ``interp`` (None uses the object's params).
            time_tol: Per-call override of ``time_tol``.
            causal: Per-call override of ``causal``.
        Returns:
            np.ndarray: (3,) float64 position.
        Raises:
            NoDataNearTimeException: As for ``idx``.
        """
        return self._lookup(t, interp, time_tol, causal, with_orientation=False)[0]

    def orientation(self, t: float, interp: Optional[bool] = None, time_tol: Optional[float] = None,
                    causal: Optional[bool] = None) -> np.ndarray:
        """
        The xyzw quaternion at ``t``; see ``_lookup``.

        Args:
            t: Query time in seconds.
            interp: Per-call override of the lookup params' ``interp`` (None uses the object's params).
            time_tol: Per-call override of ``time_tol``.
            causal: Per-call override of ``causal``.
        Returns:
            np.ndarray: (4,) float64 quaternion (x, y, z, w).
        Raises:
            NoDataNearTimeException: As for ``idx``.
            ValueError: From the Slerp, if interpolating on duplicate times equal to t.
        """
        return self._lookup(t, interp, time_tol, causal, with_orientation=True)[1]

    def T_WB(self, t: float, interp: Optional[bool] = None, time_tol: Optional[float] = None,
             causal: Optional[bool] = None) -> np.ndarray:
        """
        The 4x4 pose at ``t``, built from ``position`` and ``orientation`` (the quaternion normalized by scipy).

        Args:
            t: Query time in seconds.
            interp: Per-call override of the lookup params' ``interp`` (None uses the object's params).
            time_tol: Per-call override of ``time_tol``.
            causal: Per-call override of ``causal``.
        Returns:
            np.ndarray: 4x4 float64 transform of the body in this path's frame.
        Raises:
            NoDataNearTimeException: As for ``idx``.
            ValueError: From the Slerp, if interpolating on duplicate times equal to t.
        """
        position, orientation = self._lookup(t, interp, time_tol, causal, with_orientation=True)
        return xyz_quat_to_transform(position, orientation)

    def pose(self, t: float, interp: Optional[bool] = None, time_tol: Optional[float] = None,
             causal: Optional[bool] = None) -> np.ndarray:
        """ Same as ``T_WB``. """
        return self.T_WB(t, interp, time_tol, causal)

    # =========================================================================
    # ========================= Manipulation Methods ==========================
    # =========================================================================

    def crop_data(self, start: Decimal, end: Union[Decimal, None] = None):
        """
        Will crop the data so only values within [start, end] inclusive are kept.

        Args:
            start: The earliest timestamp to keep.
            end: The latest timestamp to keep. If None, keeps all data from ``start`` onward.
        """

        # Create boolean mask of data to keep, then apply it
        mask = ((self.timestamps >= start) & (self.timestamps <= end)) if end is not None else (self.timestamps >= start)
        self.crop_data_by_mask(mask)

    def crop_data_by_mask(self, mask: np.ndarray):
        """
        Will crop the data so only rows where ``mask`` is True are kept.

        Args:
            mask: Boolean mask over ``self.timestamps`` (and the other per-row arrays) marking which rows to keep.
        """

        self.timestamps = self.timestamps[mask]
        self.positions = self.positions[mask]
        self.orientations = self.orientations[mask]

        self._invalidate_cache()

    def shift_position(self, x_shift: float, y_shift: float, z_shift: float):
        """
        Shifts the positions of the path.

        Args:
            x_shift (float): Shift in x-axis.
            y_shift (float): Shift in y_axis.
            z_shift (float): Shift in z_axis.
        """
        self.positions[:,0] += Decimal(x_shift)
        self.positions[:,1] += Decimal(y_shift)
        self.positions[:,2] += Decimal(z_shift)

        self._invalidate_cache()

    def shift_to_start_at_identity(self):
        """
        Alter the positions and orientations based so that the first pose
        starts at Identity.
        """

        # Get pose of first robot position w.r.t world
        R_o = R.from_quat(self.orientations[0]).as_matrix()
        T_o = np.expand_dims(self.positions[0], axis=1)

        # Calculate the inverse (pose of world w.r.t first robot location)
        R_inv = R_o.T

        # Rotate positions and orientations
        self.positions = (R_inv @ (self.positions.T - T_o).astype(float)).T
        for i in range(self.len()):
            self.orientations[i] = R.from_matrix((R_inv @ R.from_quat(self.orientations[i]).as_matrix())).as_quat()

        # Convert back to decimal array
        self.positions = col_to_dec_arr(self.positions)
        self.orientations = col_to_dec_arr(self.orientations)

        # Set Coordinate Frame to None since this operation may have changed it
        self.frame = CoordinateFrame.NONE

        self._invalidate_cache()

    def interpolate_to_hz(self, target_hz: float):
        """
        Linearly interpolates position and SLERPs orientation so that path data
        is output at the desired frequency.

        Args:
            target_hz (float): Desired output frequency in Hertz (e.g. 6.0)
        """

        # Check that target_hz is valid
        if target_hz <= 0: raise ValueError("target_hz must be positive")

        # Convert timestamps to float seconds
        ts = dec_arr_to_float_arr(self.timestamps)
        pos = dec_arr_to_float_arr(self.positions)
        quat = dec_arr_to_float_arr(self.orientations)

        # Create new evenly spaced timestamps
        duration = ts[-1] - ts[0]
        num_samples = int(np.ceil(duration * target_hz)) + 1
        new_ts = np.linspace(ts[0], ts[-1], num_samples)

        # Interpolate poses
        new_pos, new_quat = interpolate_poses(ts, pos, quat, new_ts)

        # Convert back to Decimal arrays
        self.timestamps = col_to_dec_arr(new_ts)
        self.positions = col_to_dec_arr(new_pos)
        self.orientations = col_to_dec_arr(new_quat)

        self._invalidate_cache()

    # =========================================================================
    # =========================== Frame Conversions ===========================
    # =========================================================================

    def to_coordinate_frame(self, target_frame: CoordinateFrame, transform_type: TransformType = TransformType.CHANGE_OF_BASIS):
        """
        Converts positions and orientations into the target coordinate frame.

        Args:
            target_frame: The desired coordinate frame.
            transform_type: How to apply the frame change.
                ``CHANGE_OF_BASIS`` applies a similarity transform to orientations
                (R * q * R^-1) and rotates positions (default, original behaviour).
                ``ROTATION`` left-multiplies the frame change rotation onto both
                positions and orientations without the inverse on orientations.
        """
        if self.frame == target_frame:
            print(f"Data already in {target_frame.name} coordinate frame, returning...")
            return

        R_frame = CoordinateFrame.get_rotation(self.frame, target_frame)

        if transform_type == TransformType.CHANGE_OF_BASIS:
            self._convert_frame(R_frame)
        elif transform_type == TransformType.ROTATION:
            R_frame_Q = R.from_matrix(R_frame)
            self.positions = col_to_dec_arr((R_frame @ self.positions.T).T)
            self._ori_apply_rotation_left_side(R_frame_Q)

        self.frame = target_frame
        self._invalidate_cache()
        
    def redefine_local_axes(self, curr_local_frame: CoordinateFrame, target_local_frame: CoordinateFrame):
        """
        Redefines the convention used to express the robot's local (body)
        axes. Only affects orientations -- positions and the world-frame
        convention (self.frame) are left untouched.

        Args:
            curr_local_frame: The current local axes convention.
            target_local_frame: The desired local axes convention.
        """
        R_frame = R.from_matrix(CoordinateFrame.get_rotation(target_local_frame, curr_local_frame))
        self._ori_apply_rotation_right_side(R_frame)

        self._invalidate_cache()


    def apply_transformation_left_side(self, H: np.ndarray):
        """
        Applies a rigid-body transformation to the entire path.
        In terms of transformation matrices, this multiplies this path
        on the left side.

        Args:
            H: The 4x4 transformation matrix
        """

        # Apply the transformation
        H_self = np.eye(4).reshape(1, 4, 4).repeat(self.len(), axis=0)  # shape (N,4,4)
        H_self[:, :3, :3] = R.from_quat(self.orientations).as_matrix()
        H_self[:, :3, 3] = self.positions
        H_output = H @ H_self

        # Extract results and save
        self.positions = H_output [:, :3, 3]
        self.orientations = R.from_matrix(H_output[:, :3, :3]).as_quat()

        self._invalidate_cache()

    def apply_transformation_right_side(self, H: np.ndarray):
        """
        Applies a rigid-body transformation to the entire path.
        In terms of transformation matrices, this multiplies this path
        on the right side (row-vector convention).

        Args:
            H: The 4x4 transformation matrix
        """

        # Apply the transformation
        H_self = np.eye(4).reshape(1, 4, 4).repeat(self.len(), axis=0)  # shape (N,4,4)
        H_self[:, :3, :3] = R.from_quat(self.orientations).as_matrix()
        H_self[:, :3, 3] = self.positions
        H_output = H_self @ H

        # Extract results and save
        self.positions = H_output [:, :3, 3]
        self.orientations = R.from_matrix(H_output[:, :3, :3]).as_quat()

        self._invalidate_cache()

    def _convert_frame(self, R_frame: np.ndarray):
        """ Uses a change of basis to update the positions and orientations. """
        R_frame_Q = R.from_matrix(R_frame)
        self.positions = col_to_dec_arr((R_frame @ self.positions.T).T)
        self._ori_change_of_basis(R_frame_Q)

        self._invalidate_cache()

    def _ori_apply_rotation_left_side(self, R_i: R):
        """ Applies a rotation (not a change of basis) to orientations, thus stays in the same frame. """
        for i in range(self.len()):
            self.orientations[i] = (R_i * R.from_quat(self.orientations[i])).as_quat()
        self.orientations = col_to_dec_arr(self.orientations)

        self._invalidate_cache()

    def _ori_apply_rotation_right_side(self, R_i: R):
        """ Applies a rotation (not a change of basis) to orientations, thus stays in the same frame. """
        for i in range(self.len()):
            self.orientations[i] = (R.from_quat(self.orientations[i]) * R_i).as_quat()
        self.orientations = col_to_dec_arr(self.orientations)

        self._invalidate_cache()

    def _ori_change_of_basis(self, R_i: R):
        """ Applies a change of basis to orientations """
        for i in range(self.len()):
            self.orientations[i] = (R_i * R.from_quat(self.orientations[i]) * inverse_rotation(R_i)).as_quat()
        self.orientations = col_to_dec_arr(self.orientations)

        self._invalidate_cache()

    # =========================================================================
    # ============================ Class Methods ==============================
    # =========================================================================

    @classmethod
    def from_times_and_poses(cls, frame_id: str, timestamps: Union[np.ndarray, List], poses: List[np.ndarray],
                             frame: CoordinateFrame) -> PathData:
        """
        Creates a PathData from 4x4 poses, taking each translation column and its scipy xyzw quaternion.

        Args:
            frame_id: The frame the poses are expressed in.
            timestamps: (N,) timestamps in seconds.
            poses: N 4x4 rigid body transforms.
            frame: The coordinate system convention of this data.
        Returns:
            PathData: Instance of this class (default lookup params).
        Raises:
            ValueError: If a pose is not 4x4.
        """
        positions: List[np.ndarray] = []
        orientations: List[np.ndarray] = []
        for pose in poses:
            xyz, quat = transform_to_xyz_quat(pose, separate=True)
            positions.append(xyz)
            orientations.append(quat)
        return cls(frame_id, timestamps, np.array(positions), np.array(orientations), frame)

    @classmethod
    def from_ros2_bag(cls, bag_path: Union[Path, str], odom_topic: str, frame: CoordinateFrame) -> PathData:
        """
        Creates a class structure from a ROS2 bag file with a Path topic.

        Args:
            bag_path (Union[Path, str]): Path to the ROS2 bag file.
            odom_topic (str): Topic of the Path messages.
            frame: The coordinate frame of this data.
        Returns:
            PathData: Instance of this class.
        """

        # Get topic message count and typestore
        bag_wrapper = Ros2BagWrapper(bag_path, None)
        typestore: Typestore = bag_wrapper.get_typestore()
        num_msgs: int = bag_wrapper.get_topic_count(odom_topic)
        
        # Make empty arrays
        timestamps_np = np.zeros(0, dtype=Decimal)
        positions_np = np.zeros((0, 3), dtype=Decimal)
        orientations_np = np.zeros((0, 4), dtype=Decimal)

        # Setup tqdm bar & counter
        pbar = tqdm.tqdm(total=num_msgs, desc="Extracting Path...", unit=" msgs")

        # Extract the odometry information
        frame_id = None
        with Reader2(str(bag_path)) as reader:

            # Extract frame_id from first message
            connections = [x for x in reader.connections if x.topic == odom_topic]
            for conn, timestamp, rawdata in reader.messages(connections=connections):  
                msg = typestore.deserialize_cdr(rawdata, conn.msgtype)
                frame_id = msg.header.frame_id
                break

            # Extract message data
            connections = [x for x in reader.connections if x.topic == odom_topic]
            for conn, timestamp, rawdata in reader.messages(connections=connections):
                msg = typestore.deserialize_cdr(rawdata, conn.msgtype)
                
                # NOTE: Currently, this method doesn't track when each Path message 
                # is recieved, and throws away duplicate poses contained in multiple
                # Path messages.

                # Iterate through each pose in the message
                for pose in msg.poses:
                    
                    # See if we already have this pose (via timestamp)
                    ts = bag_wrapper.extract_timestamp(pose)
                    if ts in timestamps_np:
                        continue

                    # If not, extract data
                    timestamps_np = np.concatenate((timestamps_np, [ts]), axis= 0)
                    pos = pose.pose.position
                    positions_np = np.concatenate((positions_np, [[Decimal(pos.x), Decimal(pos.y), Decimal(pos.z)]]), axis=0)
                    ori = pose.pose.orientation
                    orientations_np = np.concatenate((orientations_np, [[Decimal(ori.x), Decimal(ori.y), Decimal(ori.z), Decimal(ori.w)]]), axis=0)

                    # Increment the count
                    pbar.update(1)

        # Create an OdometryData class
        return cls(frame_id, timestamps_np, positions_np, orientations_np, frame)
    
    @classmethod
    def from_evo(cls, pose_trajectory_3d: PoseTrajectory3D, frame_id: str, frame: CoordinateFrame,
                 prune_duplicates: bool = True) -> PathData:
        """
        Creates a PathData object from an evo PoseTrajectory3D object.

        Args:
            pose_trajectory_3d: An evo PoseTrajectory3D with positions, orientations, and timestamps.
            frame_id: The frame ID to assign.
            frame: The coordinate frame of this data.
            prune_duplicates: If True (default), rows with a duplicate timestamp
                (which can arise after sync.associate_trajectories) are removed,
                after verifying the duplicate's position and orientation match the
                preceding row (raises ValueError if they don't). If False, all rows
                are kept as-is and no duplicate check is performed -- in this case,
                calling from_evo() and then to_evo() reproduces the original
                PoseTrajectory3D exactly, which matters when the row count must
                stay in lockstep with another trajectory (e.g. in
                calculate_traj_errors).

        Returns:
            PathData: Instance of this class.
        """

        # Convert orientations from wxyz to xyzw
        orientations_xyzw = pose_trajectory_3d.orientations_quat_wxyz[:, [1, 2, 3, 0]]
        timestamps = pose_trajectory_3d.timestamps
        positions = pose_trajectory_3d.positions_xyz

        if prune_duplicates:
            # Remove duplicate timestamps (can arise after sync.associate_trajectories)
            duplicate_mask = np.concatenate(([False], np.diff(timestamps) == 0))
            if np.any(duplicate_mask):
                dup_indices = np.where(duplicate_mask)[0]
                for i in dup_indices:
                    if not (np.allclose(positions[i], positions[i - 1], atol=1e-9, rtol=0) and
                            np.allclose(orientations_xyzw[i], orientations_xyzw[i - 1], atol=1e-9, rtol=0)):
                        raise ValueError(f"Duplicate timestamp {timestamps[i]} at index {i} has mismatched position or orientation.")
            unique_mask = ~duplicate_mask
            timestamps = timestamps[unique_mask]
            positions = positions[unique_mask]
            orientations_xyzw = orientations_xyzw[unique_mask]

        return cls(frame_id=frame_id,
                   timestamps=timestamps,
                   positions=positions,
                   orientations=orientations_xyzw,
                   frame=frame)

    @classmethod
    def from_csv(cls, csv_path: Union[Path, str], frame_id: str, frame: CoordinateFrame,
                 header_included: bool, column_to_data: Union[List[int], None] = None,
                 separator: Union[str, None] = None, filter: Union[Tuple[str, str], None] = None,
                 ts_in_ns: bool = False, reorder_data: bool = False, skip_rows: int = 0,
                 positions_in_mm: bool = False, rotation_as_rotvec: bool = False, skip_blank_rows: bool = False,
                 frame_rate: Optional[Decimal] = None, start_time: Optional[Decimal] = None,
                 end_time: Optional[Decimal] = None) -> PathData:
        """
        Creates a class structure from a csv file. Every option after reorder_data defaults to the plain format: a
        timestamp in seconds, a position in metres and a quaternion per row.

        Args:
            csv_path (Path | str): Path to the CSV file.
            frame_id (str): The frame that this path is relative to.
            frame (CoordinateFrame): The coordinate system convention of this data.
            header_included (bool): If this csv file has a header, so we can remove it.
            column_to_data (list[int]): Tells the algorithms which columns in the csv contain which
                of the following data: ['timestamp', 'x', 'y', 'z', 'qw', 'qx', 'qy', 'qz']. Thus,
                index 0 of column_to_data should be the column that timestamp data is found in the
                csv file. With rotation_as_rotvec it has seven entries instead, for ['timestamp', 'x', 'y', 'z',
                'rx', 'ry', 'rz']. Set to None to use the columns in that order.
            separator (str | None): The separator used in the csv file. If None, will use a comma by default.
            filter: A tuple of (column_name, value), where only rows with column_name == value will be kept. If
                csv file has no headers, then `column_name` should be the index of the column as a string.
            ts_in_ns (bool): If True, assumes timestamps are in nanoseconds and converts to seconds. Otherwise,
                assumes timestamps are already in seconds.
            reorder_data (bool): If True, reorders the data to be in order of timestamps. If False,
                assumes data is already ordered by timestamp.
            skip_rows (int): Lines dropped from the top of the file before the header (if any) is read.
            positions_in_mm (bool): If True, positions are in millimetres and are converted to metres.
            rotation_as_rotvec (bool): If True, orientations are rotation vectors (axis times angle, in radians)
                instead of quaternions; vectors longer than pi are equally valid.
            skip_blank_rows (bool): If True, rows with an empty position or orientation field are dropped; otherwise
                they are kept with NaN values.
            frame_rate (Decimal | None): Only for files whose timestamp column holds frame numbers instead of times:
                the frames per second. Requires start_time.
            start_time (Decimal | None): Only with frame_rate: the time (s) of frame 0, so a frame's time is
                start_time + frame / frame_rate.
            end_time (Decimal | None): Optional, only with frame_rate: when the last frame was captured; the file's
                last frame (blank or not) must be within one frame period of it, which catches a mismatched file.

        Returns:
            PathData: Instance of this class.
        Raises:
            ValueError: If column_to_data has the wrong length for the rotation format, frame_rate and start_time
                are not given together, frame numbers are combined with ts_in_ns, or the last frame is not at
                end_time.
        """

        # Check the frame-number options come together and that the columns match the rotation format
        if (frame_rate is None) != (start_time is None) or (end_time is not None and frame_rate is None):
            raise ValueError("Frame numbers need both frame_rate and start_time (end_time is optional).")
        if frame_rate is not None and ts_in_ns:
            raise ValueError("Frame numbers are not timestamps, so ts_in_ns cannot apply to them.")
        rotation_columns: List[str] = ['rx', 'ry', 'rz'] if rotation_as_rotvec else ['qw', 'qx', 'qy', 'qz']
        desired_data: List[str] = ['timestamp', 'x', 'y', 'z'] + rotation_columns
        if column_to_data is None:
            column_to_data = list(range(len(desired_data)))
        elif len(column_to_data) != len(desired_data):
            raise ValueError(f"column_to_data needs {len(desired_data)} entries for {desired_data}, "
                             f"not {len(column_to_data)}.")
        assert np.all(np.array(column_to_data) >= 0)

        # Read the csv file
        header = 0 if header_included else None
        df1 = pd.read_csv(str(csv_path), header=header, index_col=False, sep=separator, engine='python',
                          skiprows=skip_rows)

        # Rename columns to standard names
        rename_dict = {}
        for j, ind in enumerate(column_to_data):
            rename_dict[df1.columns[ind]] = desired_data[j]
        df1 = df1.rename(columns=rename_dict)

        # Using the filter if provided, remove unwanted rows
        if filter is not None:
            df1 = df1[df1[filter[0]] == filter[1]]

        # Check the last frame (tracked or not) against end_time, then drop rows without a pose if asked
        if end_time is not None:
            last_time: Decimal = start_time + Decimal(str(df1['timestamp'].iloc[-1])) / frame_rate
            if abs(last_time - end_time) > 1 / frame_rate:
                raise ValueError(f"{csv_path}'s last frame is at {last_time} s, not within one frame of end_time "
                                 f"{end_time} s.")
        if skip_blank_rows:
            df1 = df1.dropna(subset=desired_data[1:])

        # Convert columns to NDArray[Decimal]
        timestamps_np = np.array([Decimal(str(ts)) for ts in df1['timestamp']], dtype=object)
        positions_np = np.array([[Decimal(str(x)), Decimal(str(y)), Decimal(str(z))]
                                 for x, y, z in zip(df1['x'], df1['y'], df1['z'])], dtype=object)
        if rotation_as_rotvec:
            quats: np.ndarray = R.from_rotvec(df1[rotation_columns].to_numpy(dtype=float)).as_quat()
            orientations_np = np.array([[Decimal(str(v)) for v in q] for q in quats], dtype=object)
        else:
            orientations_np = np.array([[Decimal(str(qx)), Decimal(str(qy)), Decimal(str(qz)), Decimal(str(qw))]
                                        for qx, qy, qz, qw in zip(df1['qx'], df1['qy'], df1['qz'], df1['qw'])],
                                       dtype=object)

        # Convert frame numbers or ns to seconds, and mm to m
        if frame_rate is not None:
            timestamps_np = start_time + timestamps_np / frame_rate
        if ts_in_ns:
            timestamps_np = timestamps_np / Decimal('1e9')
        if positions_in_mm:
            positions_np = positions_np / Decimal(1000)

        # Reorder the data if needed
        if reorder_data:
            print("Warning: This code is not tested yet!")
            sort_indices = np.argsort(timestamps_np)
            timestamps_np = timestamps_np[sort_indices]
            positions_np = positions_np[sort_indices]
            orientations_np = orientations_np[sort_indices]

        # Create a PathData instance
        return PathData(frame_id, timestamps_np, positions_np, orientations_np, frame)

    @classmethod
    def from_vicon_tracker_csv(cls, csv_path: Union[Path, str], xcp_path: Union[Path, str], frame_id: str,
                               frame: CoordinateFrame, utc_offset_h: int) -> PathData:
        """
        Creates a class structure from one object's Vicon Tracker CSV export, timed by its capture's .xcp file. The
        export is expected in Tracker's defaults: FrameIndex timestamps (frame, sub frame) and the object's Global
        Angle as rotation vectors in radians (Tracker's helical format; unwrapped vectors longer than pi are
        expected) followed by its position in mm. Its second line is the frame rate, and frames where the object was
        not tracked are blank and dropped.

        NOTE: This function has not been human-verified yet.

        Args:
            csv_path (Path | str): Path to the CSV export.
            xcp_path (Path | str): Path to the same capture's .xcp, for its start and end times (see
                read_vicon_capture_times).
            frame_id (str): The frame that this path is relative to.
            frame (CoordinateFrame): The coordinate system convention of this data.
            utc_offset_h (int): The VICON PC's standard-time UTC offset in hours (e.g. -5 for EST).
        Returns:
            PathData: Instance of this class.
        Raises:
            ValueError: If the export's column or unit lines are not Tracker's defaults for one object, or its last
                frame does not match the .xcp's end time.
        """
        with open(csv_path, encoding='utf-8-sig') as f:
            header_lines: List[str] = [f.readline().strip() for _ in range(5)]
        if header_lines[3:] != ["Frame,Sub Frame,RX,RY,RZ,TX,TY,TZ", ",,rad,rad,rad,mm,mm,mm"]:
            raise ValueError(f"{csv_path} is not a Vicon Tracker export of one object's rotation vector (rad) and "
                             f"position (mm): its column and unit lines are {header_lines[3:]}.")
        start_time, end_time = read_vicon_capture_times(xcp_path, utc_offset_h)
        return cls.from_csv(csv_path, frame_id, frame, header_included=False, column_to_data=[0, 5, 6, 7, 2, 3, 4],
                            skip_rows=5, positions_in_mm=True, rotation_as_rotvec=True, skip_blank_rows=True,
                            frame_rate=Decimal(header_lines[1].split(',')[0]), start_time=start_time,
                            end_time=end_time)

    @classmethod
    def from_txt(cls, file_path: Union[Path, str], frame_id: str, frame: CoordinateFrame,
                 header_included: bool, column_to_data: Union[List[int], None] = None):
        """
        Creates a PathData class from a text file.

        Args:
            file_path (Path | str): Path to the file containing the path data.
            frame_id (str): The frame where this path is relative to.
            frame (CoordinateFrame): The coordinate system convention of this data.
            header_included (bool): If this text file has a header, so we can remove it.
            column_to_data (list[int]): Tells the algorithms which columns in the text file contain which
                of the following data: ['timestamp', 'x', 'y', 'z', 'qw', 'qx', 'qy', 'qz']. Thus,
                index 0 of column_to_data should be the column that timestamp data is found in the
                text file. Set to None to use [0,1,2,3,4,5,6,7].
        Returns:
            PathData: Instance of this class.
        """

        # If column_to_data is None, assume default
        if column_to_data is None:
            column_to_data = [0,1,2,3,4,5,6,7]
        else:
            # Check column_to_data values are valid
            assert np.all(np.array(column_to_data) >= 0)
            assert len(column_to_data) == 8

        # Count the number of lines in the file
        line_count = 0
        with open(str(file_path), 'r') as file:
            for _ in file:
                line_count += 1

        # Setup arrays to hold data
        timestamps_np = np.zeros((line_count), dtype=object)
        positions_np = np.zeros((line_count, 3), dtype=object)
        orientations_np = np.zeros((line_count, 4), dtype=object)

        # Open the txt file and read in the data
        with open(str(file_path), 'r') as file:
            for i, line in enumerate(file):
                line_split = line.split(' ')
                timestamps_np[i] = line_split[column_to_data[0]]
                positions_np[i] = np.array([line_split[column_to_data[1]], line_split[column_to_data[2]], line_split[column_to_data[3]]])
                orientations_np[i] = np.array([line_split[column_to_data[5]], line_split[column_to_data[6]], line_split[column_to_data[7]], line_split[column_to_data[4]]])

        # Remove the header
        if header_included:
            timestamps_np = timestamps_np[1:]
            positions_np = positions_np[1:]
            orientations_np = orientations_np[1:]

        # Create a PathData instance
        return PathData(frame_id, timestamps_np, positions_np, orientations_np, frame)

    @classmethod
    def from_tum(cls, file_path: Union[Path, str], frame_id: str, frame: CoordinateFrame) -> PathData:
        """
        Creates a PathData class from a TUM RGB-D dataset trajectory format text file.

        Each row must contain 8 space-separated values::

            timestamp x y z q_x q_y q_z q_w

        where ``timestamp`` is in seconds and the orientation quaternion is in
        ``(x, y, z, w)`` order.

        Args:
            file_path (Path | str): Path to the TUM trajectory file.
            frame_id (str): The frame where this path is relative to.
            frame (CoordinateFrame): The coordinate system convention of this data.

        Returns:
            PathData: Instance of this class.
        """
        # TUM order: ts x y z qx qy qz qw
        # column_to_data: ts=0, x=1, y=2, z=3, qw=7, qx=4, qy=5, qz=6
        return cls.from_txt(file_path, frame_id, frame,
                            header_included=False,
                            column_to_data=[0, 1, 2, 3, 7, 4, 5, 6])

    @classmethod
    def from_g2o(cls, g2o_path: Union[Path, str], time_path: Union[Path, str],
                 robot: str, frame_id: str, frame: CoordinateFrame,
                 names_override: Union[dict, None] = None) -> PathData:
        """
        Creates a PathData instance from a g2o file containing VERTEX_SE3:QUAT entries.

        Only VERTEX_SE3:QUAT entries are read; EDGE_SE3:QUAT entries are ignored.
        GTSAM symbol keys are decoded as ``character = chr(key >> 56)`` and
        ``index = key & ((1 << 56) - 1)``. If ``names_override`` is provided,
        character keys are remapped before matching against ``robot``.

        The g2o quaternion order is (qx, qy, qz, qw), which matches the xyzw
        convention used by this class.

        Args:
            g2o_path: Path to the .g2o file.
            time_path: Path to a timestamp file. Each line contains
                ``robot_id keyframe_id timestamp_ns [ignored...]``, where
                ``robot_id`` is ``ord(char) - ord('a')``.
            robot: Name of the robot whose poses to extract. Matched against the
                decoded character key (e.g. ``'a'``) or, if ``names_override`` is
                provided, against the remapped name.
            frame_id: The frame ID to assign to the returned PathData.
            frame: The coordinate frame convention of this data.
            names_override: Optional dict mapping decoded character keys to
                desired robot names (e.g. ``{'a': 'aerial-07', 'b': 'ground-03'}``).
                Characters not present in the dict are kept as-is.

        Returns:
            PathData instance containing only the poses for the requested robot,
            sorted by keyframe index.
        """

        # Create lookup mapping robot id and keyframe id to timestamp
        time_lookup: Dict[Tuple[int, int], Decimal] = {}
        with open(str(time_path), 'r') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                parts = line.split()
                robot_id = int(parts[0])
                keyframe_id = int(parts[1])
                timestamp_ns = Decimal(parts[2])
                time_lookup[(robot_id, keyframe_id)] = timestamp_ns / Decimal("1000000000")


        vertices = []
        with open(str(g2o_path), 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                if not line.startswith("VERTEX_SE3:QUAT"):
                    continue

                parts = line.split()
                key = int(parts[1])
                char = chr(key >> 56)
                idx = key & ((1 << 56) - 1)

                name = names_override.get(char, char) if names_override is not None else char
                if name != robot:
                    continue

                x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
                qx, qy, qz, qw = float(parts[5]), float(parts[6]), float(parts[7]), float(parts[8])
                vertices.append((idx, char, [x, y, z], [qx, qy, qz, qw]))

        vertices.sort(key=lambda v: v[0])
        if not vertices:
            raise ValueError(f"No data found for robot '{robot}' in {g2o_path}.")

        timestamps = []
        positions = []
        orientations = []
        for idx, char, pos, ori in vertices:
            robot_id = ord(char) - ord('a')
            timestamps.append(time_lookup[(robot_id, idx)])
            positions.append(pos)
            orientations.append(ori)

        return PathData(
            frame_id=frame_id,
            timestamps=np.array(timestamps, dtype=object),
            positions=np.array(positions, dtype=object),
            orientations=np.array(orientations, dtype=object),
            frame=frame,
        )

    # =========================================================================
    # ============================ Visualization ==============================
    # =========================================================================

    @staticmethod
    def visualize_2D(dataList: List[PathData], isGTList: List[bool], colorList: List[str], nameList: List[str],
                     save_path: Union[str, None] = None, no_background: bool = False, line_width: float = 1.0,
                     show_grid: bool = False, legend: bool = True,
                     no_border: bool = False, disable_x_label: bool = False, disable_y_label: bool = False,
                     google_maps_scale_bar: bool = False, google_maps_scale_bar_loc: str ="bottom-right",
                     gt_color_lightness_range_val: int = 3,
                     background_image_path: str | None = None,
                     background_image_x_edge: float | None = None, ax: plt.Axes | None = None,
                     background_image_extent_offsets: Union[Tuple[float, float], None] = None,
                     loop_closure_data=None, lc_line_width: float = 0.8,
                     title: str | None = None, lc_errors_vmax: float = 50.0,
                     yaw_rotation_deg: float = 0.0, label_suffixes: bool = True,
                     gt_linestyle: Union[str, Tuple] = "dotted", exact_est_colors: bool = False,
                     only_type1_fonts: bool = False,
                     figsize: Union[Tuple[float, float], None] = None, ylim_crop_fraction: float = 0.0,
                     legend_patches_above: bool = False, legend_rows: int = 1):
        """
        Plot all PathData objects on a 2D XY plane.

        Args:
            dataList: All PathData objects to plot.
            isGTList: Whether or not each PathData object is GT.
            colorList: Colors to assign to each PathData object (as hex strings starting with #).
            nameList: Robot names corresponding to each PathData object.
            save_path: If provided, figure will be saved to the location. Otherwise, show the figure.
                This does nothing if ax is not None.
            no_background: If true, plot with a transparent background.
            line_width: Width of trajectory lines in the plot.
            show_grid: Whether to draw a grid on the plot.
            legend: If true, include a legend, with one entry per distinct label.
            no_border: If true, remove the x & y axes.
            disable_x_label: Remove the x label.
            disable_y_label: Remove the y label.
            google_maps_scale_bar: Whether to add a Google Maps-like scale bar onto the plot.
            google_maps_scale_bar_loc: Location for the scale bar.
            background_image_path: Path to an image to plot in the background; It is assumed
                that the center of the image corresponds to x=0 & y=0 in the PataData frames.
            background_image_x_edge: The distance in meters from center of image to the x edge.
            background_image_extent_offets: XY locations where the image center should be located.
            ax: If passed, plot is drawn onto these axes instead of on a new figure.
            loop_closure_data: If provided, a LoopClosureData instance whose loop closures are
                drawn as lines connecting the estimated (non-GT) trajectories in dataList, using
                each robot's first non-GT PathData entry to interpolate positions. If its
                ``.results`` (from ``calculate_errors``) is populated, lines are colored by
                translation error instead of plain white.
            lc_line_width: Width of the loop closure connector lines.
            title: Optional plot title.
            lc_errors_vmax: Upper bound (m) of the translation-error colormap used when
                ``loop_closure_data.results`` is populated.
            yaw_rotation_deg: Rotates every PathData in dataList about the Z axis passing
                through the center of their combined axis-aligned bounding box, by this many
                degrees, before plotting (e.g. to align GT trajectories with a background
                image that isn't exactly aligned with the GT's XY axes). Operates on copies,
                so it has no effect on the original PathData objects. The background image
                itself is not rotated.
            label_suffixes: If true, legend labels are ``"<name> (GT)"`` / ``"<name> (Est.)"``;
                otherwise just ``"<name>"``.
            gt_linestyle: Matplotlib linestyle for GT trajectories, a named style or an
                ``(offset, (on, off, ...))`` dash tuple.
            exact_est_colors: If true, non-GT trajectories are drawn in exactly their colorList
                color; otherwise at the fixed lightness of their color's palette. GT is unaffected.
            only_type1_fonts: If true, a saved PDF embeds only Type 1 fonts, as papers require, by
                typesetting all text with LaTeX in Helvetica through the save. With ``ax``, this
                covers only the text drawn here.
            figsize: Size (inches) of the figure created when ax is None.
            ylim_crop_fraction: Fraction of the y range trimmed off both the top and the bottom.
            legend_patches_above: If true (and ``legend``), the legend is frameless and centered
                above the plot, with each estimate's entry a patch in its drawn color and GT's its line.
            legend_rows: Number of rows of the ``legend_patches_above`` legend, filled in reading order.

        Raises:
            RuntimeError: If ``only_type1_fonts`` is true but no ``latex`` executable is installed.
        """

        # Check lengths of arguments
        if len(dataList) != len(isGTList) or len(dataList) != len(colorList) or len(dataList) != len(nameList):
            raise ValueError("Lengths of all Lists must be equal!")
        num_data_objs = len(dataList)

        # Rotate copies of the trajectories about the center of their combined bounding box,
        # leaving the originals untouched
        if yaw_rotation_deg != 0.0:
            all_positions = np.concatenate([dec_arr_to_float_arr(path.positions) for path in dataList])
            bbox_center = (all_positions.min(axis=0) + all_positions.max(axis=0)) / 2.0

            rot_mat = R.from_euler('z', yaw_rotation_deg, degrees=True).as_matrix()
            H = np.eye(4)
            H[:3, :3] = rot_mat
            H[:3, 3] = bbox_center - rot_mat @ bbox_center

            dataList = [copy.deepcopy(path) for path in dataList]
            for path in dataList:
                path.apply_transformation_left_side(H)

        # Check other argument requirements
        if gt_color_lightness_range_val < 0 or gt_color_lightness_range_val >= 20:
            raise ValueError("gt_color_lightness_range_val must be between 0 and 19 inclusive!")

        # Convert hex colors to a palette with varying lightness
        paletteList = visualization_utils.build_color_palette(colorList)

        # LaTeX typesetting makes PDFs embed only Type 1 fonts (matplotlib embeds Type 3 by default)
        rc_overrides: Dict[str, Union[bool, str]] = {}
        if only_type1_fonts:
            if shutil.which("latex") is None:
                raise RuntimeError("only_type1_fonts typesets text with LaTeX to embed only Type 1 fonts, but no "
                                   "'latex' executable was found; install a TeX distribution (see the installation docs).")
            rc_overrides = {"text.usetex": True, "font.family": "sans-serif",
                            "text.latex.preamble": r"\usepackage{helvet}\renewcommand{\familydefault}{\sfdefault}"}

        # usetex is read when each text object is created and the preamble at save, so the context covers both
        with plt.rc_context(rc_overrides):
            # Create the figure or use the provided axes
            created_fig = False
            if ax is None:
                fig, axs = plt.subplots(1, 1, figsize=figsize)
                created_fig = True
            else:
                axs = ax
                fig = axs.figure
            if no_background:
                fig.patch.set_facecolor('white')
                axs.set_facecolor('none')
            else:
                fig.patch.set_facecolor('white')
                axs.set_facecolor("#F0F0F0")

            # Draw background image
            if background_image_path is not None:
                visualization_utils.draw_background_image(axs, background_image_path, background_image_x_edge,
                                                            background_image_extent_offsets)

            # Calculate trajectory bounds
            xy_list = [dec_arr_to_float_arr(path.positions[:, :2]) for path in dataList]
            (x_min, x_max), (y_min, y_max) = visualization_utils.compute_bounds_and_aspect(xy_list)

            # Plot loop closures (drawn before trajectories so they appear underneath)
            if loop_closure_data is not None:
                name_to_est: dict = {}
                for _path, _is_gt, _name in zip(dataList, isGTList, nameList):
                    if not _is_gt and _name not in name_to_est:
                        name_to_est[_name] = _path

                pos_cache: dict = {}
                for _name, _path in name_to_est.items():
                    _ts = dec_arr_to_float_arr(_path.timestamps).astype(float)
                    _x = dec_arr_to_float_arr(_path.positions[:, 0]).astype(float)
                    _y = dec_arr_to_float_arr(_path.positions[:, 1]).astype(float)
                    pos_cache[_name] = (_ts, _x, _y)

                if loop_closure_data.results is not None:
                    trans_errs = np.asarray(loop_closure_data.results.translation_errors, dtype=float)
                    lc_norm = mcolors.Normalize(vmin=0, vmax=lc_errors_vmax, clip=True)
                    lc_cmap = mcolors.LinearSegmentedColormap.from_list(
                        "lc_cmap", ["#1a9641", "#a6611a", "#d7191c"])

                for _i in range(loop_closure_data.num_loop_closures):
                    _name_a, _name_b = loop_closure_data.names[_i]
                    if _name_a not in pos_cache or _name_b not in pos_cache:
                        print("Warning: LC robot not found in pos_cache!")
                        continue
                    _ts_a = float(loop_closure_data.timestamps_a[_i])
                    _ts_b = float(loop_closure_data.timestamps_b[_i])
                    _ts_arr_a, _x_a, _y_a = pos_cache[_name_a]
                    _ts_arr_b, _x_b, _y_b = pos_cache[_name_b]
                    _xa = float(np.interp(_ts_a, _ts_arr_a, _x_a))
                    _ya = float(np.interp(_ts_a, _ts_arr_a, _y_a))
                    _xb = float(np.interp(_ts_b, _ts_arr_b, _x_b))
                    _yb = float(np.interp(_ts_b, _ts_arr_b, _y_b))
                    _color = lc_cmap(lc_norm(trans_errs[_i])) if loop_closure_data.results is not None else (1.0, 1.0, 1.0, 0.6)
                    axs.plot([_xa, _xb], [_ya, _yb], color=_color, linewidth=lc_line_width, zorder=3)
                    axs.plot([_xa, _xb], [_ya, _yb], 'o', color='black', markersize=3, zorder=4)

                if loop_closure_data.results is not None:
                    _sm = plt.cm.ScalarMappable(norm=lc_norm, cmap=lc_cmap)
                    _sm.set_array([])
                    fig.colorbar(_sm, ax=axs, label="LC Translation Error (m)", shrink=0.8)

            # Plot the trajectories, keeping each label's first line (and whether it's GT) for the legend
            legend_entries: Dict[str, Tuple[plt.Line2D, bool]] = {}
            for i in range(num_data_objs):
                label = nameList[i] + ((" (GT)" if isGTList[i] else " (Est.)") if label_suffixes else "")
                linestyle = (gt_linestyle if isGTList[i] else None)
                if isGTList[i]:
                    color = paletteList[i][gt_color_lightness_range_val]
                else:
                    color = colorList[i] if exact_est_colors else paletteList[i][9]
                line, = axs.plot(dataList[i].positions[:,0], dataList[i].positions[:,1],
                                 label=label, color=color, linewidth=line_width, linestyle=linestyle, zorder=2)
                legend_entries.setdefault(label, (line, isGTList[i]))
    
            # Set the new limits that respect the aspect ratio, cropping y if requested
            y_crop = ylim_crop_fraction * (y_max - y_min)
            axs.set_xlim(x_min, x_max)
            axs.set_ylim(y_min + y_crop, y_max - y_crop)
            axs.set_aspect('equal', adjustable='box')
        
            # Make the tick spacing match
            yticks = axs.get_yticks()
            if len(yticks) > 1:
                y_spacing = yticks[1] - yticks[0]
                axs.xaxis.set_major_locator(MultipleLocator(y_spacing))

            # Adjust the spines
            for spine in axs.spines.values():
                spine.set_edgecolor('black')
                spine.set_linewidth(0.75)

            # Add Grid if Desired
            if show_grid:
                axs.grid(True, color="gray", linestyle="--", linewidth=0.5, alpha=0.7)
            else:
                axs.grid(False)

            # Add labels
            if not disable_x_label:
                axs.set_xlabel("X (meters)")
            if not disable_y_label:
                axs.set_ylabel("Y (meters)")

            # Additional configurable parameters
            labels: List[str] = list(legend_entries)
            if legend and legend_patches_above:
                handles = [line if is_gt else Patch(facecolor=line.get_color(), edgecolor="none")
                           for line, is_gt in legend_entries.values()]

                # Legends fill column by column, so reorder entries to fill the rows in order instead
                ncol: int = math.ceil(len(labels) / legend_rows)
                order: List[int] = [row * ncol + col for col in range(ncol) for row in range(legend_rows)
                                    if row * ncol + col < len(labels)]
                axs.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center",
                           bbox_to_anchor=(0.5, 1.0), ncol=ncol, frameon=False, fontsize=13)
            elif legend:
                axs.legend([line for line, _ in legend_entries.values()], labels)
            if no_border:
                axs.set_axis_off()

            # Helper function to make a Google Maps like Scale Bar
            def add_google_maps_scale(ax, length_m: float, location: str):
                # Metric calculations
                metric_label = f"{int(length_m)} m" if length_m < 1000 else f"{length_m/1000:.1g} km"
            
                # American calculations
                exact_ft = length_m * 3.28084
                if exact_ft < 5280:
                    rounded_ft = int(exact_ft // 25) * 25
                    if rounded_ft == 0: 
                        rounded_ft = 25 
                    american_label = f"{rounded_ft} ft"
                    american_width_m = rounded_ft / 3.28084
                else:
                    miles = exact_ft / 5280
                    rounded_mi = math.floor(miles * 10) / 10.0
                    if rounded_mi == 0: rounded_mi = 0.1
                    american_label = f"{rounded_mi:.1f} mi"
                    american_width_m = rounded_mi * 1609.34

                # 3. Geometry Setup
                xmin, xmax = ax.get_xlim()
                range_m = xmax - xmin
            
                tick_h = 0.025
                if location == "bottom-right":
                    end_x = 0.93
                    y_center = 0.12
                elif location == "top-right":
                    end_x = 0.93
                    y_center = 0.88
                else:
                    raise ValueError("location must be 'top-right' or 'bottom-right'")
            
                # Fractional widths for both bars
                frac_m = length_m / range_m
                frac_am = american_width_m / range_m

                # 4. Styling
                main_color = "#373737"
                pe_text = [path_effects.withStroke(linewidth=2.5, foreground='white')]
                pe_line = [path_effects.withStroke(linewidth=5, foreground='white')]
            
                line_params = {'color': main_color, 'transform': ax.transAxes, 'lw': 3.0, 
                            'path_effects': pe_line, 'solid_capstyle': 'round', 'zorder': 10}
                text_params = {'color': main_color, 'transform': ax.transAxes, 'ha': 'right', 
                            'path_effects': pe_text, 'fontsize': 18, 'weight': 'black', 'zorder': 11}

                # --- DRAW METRIC (TOP) ---
                m_start_x = end_x - frac_m
                am_start_x = end_x - frac_am
                # Horizontal and L-brackets (upward)
                ax.plot([m_start_x, end_x], [y_center, y_center], **line_params)
                ax.plot([m_start_x, m_start_x], [y_center, y_center + tick_h], **line_params)
                ax.plot([end_x, end_x], [y_center, y_center + tick_h], **line_params)
                ax.text(am_start_x + 0.9 * (end_x - am_start_x), y_center + 0.01, metric_label, va='bottom', **text_params)

                # --- DRAW AMERICAN (BOTTOM) ---
                # Horizontal and L-brackets (downward)
                ax.plot([am_start_x, end_x], [y_center, y_center], **line_params)
                ax.plot([am_start_x, am_start_x], [y_center, y_center - tick_h], **line_params)
                ax.plot([end_x, end_x], [y_center, y_center - tick_h], **line_params)
                ax.text(am_start_x + 0.9 * (end_x - am_start_x), y_center - 0.018, american_label, va='top', **text_params)

                # Re-draw grey lines on top to clean up the white stroke overlaps
                clean_params = {'color': main_color, 'transform': ax.transAxes, 'lw': 2.5, 'zorder': 12}
                ax.plot([m_start_x, end_x], [y_center, y_center], **clean_params)
                ax.plot([m_start_x, m_start_x], [y_center, y_center + tick_h], **clean_params)
                ax.plot([end_x, end_x], [y_center, y_center + tick_h], **clean_params)
                ax.plot([am_start_x, end_x], [y_center, y_center], **clean_params)
                ax.plot([am_start_x, am_start_x], [y_center, y_center - tick_h], **clean_params)
                ax.plot([end_x, end_x], [y_center, y_center - tick_h], **clean_params)

            # Draw a google maps scale bar
            if google_maps_scale_bar:
                range_m = x_max - x_min
                target_length = range_m * 0.25
                if target_length < 10: suggested_length = target_length
                else: suggested_length = int(round(target_length / 10.0)) * 10
                add_google_maps_scale(axs, suggested_length, google_maps_scale_bar_loc)

            if title is not None:
                axs.set_title(title)

            # Save/Plot the results
            if created_fig:
                if save_path is not None:
                    pad = 0.05 if title is not None else 0
                    fig.savefig(save_path, format="pdf", bbox_inches="tight", pad_inches=pad)
                else:
                    plt.show()
                plt.close(fig)

        return axs

    @staticmethod
    def visualize_2D_video(dataList: List[PathData], colorList: List[str], nameList: List[str],
                            video_duration_sec: float, fps: int = 30, save_path: Union[str, None] = None,
                            background_image_path: str | None = None,
                            background_image_x_edge: float | None = None,
                            background_image_extent_offsets: Union[Tuple[float, float], None] = None,
                            no_border: bool = False, show_grid: bool = False, legend: bool = True,
                            title: str | None = None,
                            dot_radius_px: float = 8.0, glow_radius_px: float = 20.0,
                            fade_trail_decay: float = 0.80, fade_trail_floor: float = 0.0,
                            constant_trail_width_px: float = 2.0, fade_trail_width_px: float = 2.0,
                            frame_width_px: int = 1280) -> None:
        """
        Renders an animated video of all PathData objects' XY positions over
        time, on top of an optional background environment image. Each robot
        leaves two trails behind its current position: a constant trail that
        never fades (its full path so far) and a fading trail that highlights
        recent motion, decaying to fade_trail_floor and then holding.

        Args:
            dataList: All PathData objects to animate.
            colorList: Colors to assign to each PathData object (as hex strings starting with #).
            nameList: Robot names corresponding to each PathData object.
            video_duration_sec: Duration of the output video, in seconds. Every
                robot's trajectory is time-warped to fit within this duration.
            fps: Output video frame rate.
            save_path: If provided, video is encoded and saved to this path (.mp4).
                Otherwise, played back live in a window.
            background_image_path: Path to an image to plot in the background; it is
                assumed that the center of the image corresponds to x=0 & y=0 in the
                PathData frames, unless background_image_extent_offsets shifts it.
            background_image_x_edge: The distance in meters from center of image to the x edge.
            background_image_extent_offsets: XY location where the image center should be placed.
            no_border: If true, remove the x & y axes from the background render.
            show_grid: Whether to draw a grid on the background render.
            legend: If true, draw a color-coded legend of robot names in the top-left corner.
            title: Optional video title, drawn across the top of every frame.
            dot_radius_px: Radius of the solid marker at each robot's current position.
            glow_radius_px: Radius of the blurred glow halo behind each marker.
            fade_trail_decay: Per-frame multiplicative decay of the fading trail's opacity, in (0, 1).
            fade_trail_floor: Opacity the fading trail decays to and then holds at, in [0, 1).
            constant_trail_width_px: Width of the permanent, never-fading trail.
            fade_trail_width_px: Width of the fading trail.
            frame_width_px: Output video width in pixels; height is derived from the
                background's aspect ratio.

        Raises:
            ValueError: If dataList, colorList, and nameList aren't the same length.
        """
        if len(dataList) != len(colorList) or len(dataList) != len(nameList):
            raise ValueError("Lengths of all Lists must be equal!")

        # Render the static background once with matplotlib, reusing visualize_2D's
        # background/bounds logic so the map lines up exactly with the static plots.
        fig, axs = plt.subplots(1, 1)
        fig.patch.set_facecolor('white')
        axs.set_facecolor("#F0F0F0")
        if background_image_path is not None:
            visualization_utils.draw_background_image(axs, background_image_path, background_image_x_edge,
                                                        background_image_extent_offsets)

        xy_list = [dec_arr_to_float_arr(path.positions[:, :2]) for path in dataList]
        xlim, ylim = visualization_utils.compute_bounds_and_aspect(xy_list)
        axs.set_xlim(*xlim)
        axs.set_ylim(*ylim)
        axs.set_aspect('equal', adjustable='box')
        if show_grid:
            axs.grid(True, color="gray", linestyle="--", linewidth=0.5, alpha=0.7)
        else:
            axs.grid(False)
        if no_border:
            axs.set_axis_off()

        # Render the background frame and prepare for OpenCV. The full canvas buffer
        # includes the figure's margins (axis labels, ticks, padding), which don't
        # correspond to xlim/ylim, so crop to just the axes' pixel bounding box before
        # resizing -- otherwise robot positions (mapped via VideoGenerator's
        # _world_to_pixel, which assumes the background spans exactly xlim/ylim) won't
        # line up with the background image.
        frame_height_px = int(round(frame_width_px * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])))
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bbox = axs.get_window_extent(renderer)
        background_rgba = np.asarray(fig.canvas.buffer_rgba())
        canvas_height_px = background_rgba.shape[0]
        row0, row1 = canvas_height_px - bbox.y1, canvas_height_px - bbox.y0
        col0, col1 = bbox.x0, bbox.x1
        background_rgba = background_rgba[int(round(row0)):int(round(row1)), int(round(col0)):int(round(col1))]
        background = cv2.cvtColor(background_rgba, cv2.COLOR_RGBA2BGR)
        background = cv2.resize(background, (frame_width_px, frame_height_px))
        plt.close(fig)

        # Extract each robot's raw timestamps and colors, and delegate rendering to VideoGenerator
        timestamps_list = [dec_arr_to_float_arr(path.timestamps).astype(float) for path in dataList]
        paletteList = visualization_utils.build_color_palette(colorList)
        colors_bgr = [tuple(int(round(c * 255)) for c in reversed(rgb[9])) for rgb in paletteList]

        generator = VideoGenerator(background, fps, xlim, ylim, save_path=save_path,
                                    dot_radius_px=dot_radius_px, glow_radius_px=glow_radius_px,
                                    fade_trail_decay=fade_trail_decay, fade_trail_floor=fade_trail_floor,
                                    constant_trail_width_px=constant_trail_width_px,
                                    fade_trail_width_px=fade_trail_width_px)
        generator.generate_traj_video_overlaid_on_env(timestamps_list, xy_list, colors_bgr, video_duration_sec,
                                                      names=nameList if legend else None, title=title)

    def visualize_3D(self, otherList: List[PathData], titles: List[str], axes_length: Union[float, List[float]] = 10.0, axes_interval: Union[int, List[int]] = 1000, save_path: Optional[Union[Path, str]] = None):
        """
        Visualizes this PathData (and all others included in otherList) on a single plot.

        Args:
            otherList (List[PathData]): All other PathData objects whose path should also be visualized on this plot.
            titles (List[str]): Titles for each PathData object, starting with self.
            save_path (Path | str | None): If provided, saves the figure to this path instead of displaying it.
        """

        def draw_axes(data: PathData, axes_length: int, axes_interval: int):
            """Helper function that visualizes orientation along the trajectory path with axes."""

            for i in range(0, data.len(), axes_interval):
                # Extract data
                pos = data.positions[i].astype(np.float64)
                quat = data.orientations[i].astype(np.float64)
                rot = R.from_quat(quat)

                # Define unit vectors for X, Y, Z in local frame
                x_axis = rot.apply([1, 0, 0])
                y_axis = rot.apply([0, 1, 0])
                z_axis = rot.apply([0, 0, 1])

                # Plot axes
                ax.quiver(*pos, *x_axis, length=axes_length, color='r', normalize=True, linewidth=0.8)
                ax.quiver(*pos, *y_axis, length=axes_length, color='g', normalize=True, linewidth=0.8)
                ax.quiver(*pos, *z_axis, length=axes_length, color='b', normalize=True, linewidth=0.8)

        # Ensure that the lists are of the proper sizes
        if (len(otherList) + 1) != len(titles):
            raise ValueError("Length of titles should be one more than length of otherlist!")

        # Build a 3D plot
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        ax.plot(self.positions[:,0].astype(np.float64), 
                self.positions[:,1].astype(np.float64), 
                self.positions[:,2].astype(np.float64), label=titles[0])
        for i, other in enumerate(otherList):
            ax.plot(other.positions[:,0].astype(np.float64), 
                    other.positions[:,1].astype(np.float64), 
                    other.positions[:,2].astype(np.float64), 
                    label=titles[1+i])
            
        # Handle axes_length and axes_interval if they are lists
        if isinstance(axes_length, list):
            if len(axes_length) != (len(otherList) + 1):
                raise ValueError("If axes_length is a list, it must be the same length as otherList + 1!")
        else: axes_length: list[float] = [axes_length] * (len(otherList) + 1)

        if isinstance(axes_interval, list):
            if len(axes_interval) != (len(otherList) + 1):
                raise ValueError("If axes_interval is a list, it must be the same length as otherList + 1!")
        else: axes_interval: list[int] = [axes_interval] * (len(otherList) + 1)

        # Draw orientation axes (X = red, Y = green, Z = blue)
        draw_axes(self, axes_length=axes_length[0], axes_interval=axes_interval[0])
        for i, other in enumerate(otherList):
            draw_axes(other, axes_length=axes_length[i+1], axes_interval=axes_interval[i+1])

        # Set labels
        ax.set_title("Trajectory Comparison with Full Orientation")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.legend()

        # Concatenate all x, y and z values together
        all_x = self.positions[:,0]
        all_y = self.positions[:,1]
        all_z = self.positions[:,2]
        for other in otherList:
            all_x = np.concatenate((all_x, other.positions[:,0]))
            all_y = np.concatenate((all_y, other.positions[:,1]))
            all_z = np.concatenate((all_z, other.positions[:,2]))
        all_x = all_x.astype(np.float64)
        all_y = all_y.astype(np.float64)
        all_z = all_z.astype(np.float64)

        # Set an equal scale for all axes
        x_center = (all_x.max() + all_x.min()) / 2
        y_center = (all_y.max() + all_y.min()) / 2
        z_center = (all_z.max() + all_z.min()) / 2
        max_range = max(all_x.max() - all_x.min(), all_y.max() - all_y.min(), all_z.max() - all_z.min()) / 2
        ax.set_xlim(x_center - max_range, x_center + max_range)
        ax.set_ylim(y_center - max_range, y_center + max_range)
        ax.set_zlim(z_center - max_range, z_center + max_range)

        plt.tight_layout()
        if save_path is not None:
            plt.savefig(save_path)
            plt.close(fig)
        else:
            plt.show()
    
    # =========================================================================
    # ============================ Export Methods =============================
    # =========================================================================

    def to_csv(self, csv_path: Union[Path, str], write_header: bool = True):
        """
        Writes the path data to a .csv file. Note that data will be
        saved in the following order: timestamp, pos.x, pos.y, pos.z,
        ori.w, ori.x, ori.y, ori.z. Timestamp is in seconds.

        Args:
            csv_path (Path | str): Path to the output csv file.
            write_header (bool): If false, skip the header row.

        Raises:
            ValueError: If the output file already exists.
        """

        # setup tqdm
        pbar = tqdm.tqdm(total=None, desc="Saving to csv... ", unit=" frames")

        # Check that file path doesn't already exist
        file_path = Path(csv_path)
        if os.path.exists(file_path):
            raise ValueError(f"Output file already exists: {file_path}")

        # Open csv file
        with open(file_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile, delimiter=',')

            # Write the first row
            if write_header:
                writer.writerow(['timestamp', 'x', 'y', 'z', 'qw', 'qx', 'qy', 'qz'])

            # Write message data to the csv file
            for i in range(len(self.timestamps)):
                writer.writerow([str(self.timestamps[i]),
                    str(self.positions[i][0]), str(self.positions[i][1]), str(self.positions[i][2]),
                    str(self.orientations[i][3]), str(self.orientations[i][0]), str(self.orientations[i][1]),
                    str(self.orientations[i][2])])
                pbar.update(1)

    def to_kimera_multi_gt_csv(self, csv_path: Union[Path, str]):
        """
        Writes the path in robotdatapy's Kimera-Multi ground-truth csv layout, overwriting any existing file: a
        ``#timestamp_kf,x,y,z,qw,qx,qy,qz`` header, then per timestamp ``int(t/1e-9)``, the position and the
        quaternion in w, x, y, z order, each row read through ``position``/``orientation``
        with this object's lookup params and floats written as Python ``repr``.

        Args:
            csv_path (Path | str): Path to the output csv file.
        Raises:
            NoDataNearTimeException: If a lookup at a stored timestamp is out of tolerance.
            ValueError: If interpolating on duplicate timestamps.
        """
        rows: List[list] = [['#timestamp_kf', 'x', 'y', 'z', 'qw', 'qx', 'qy', 'qz']]
        for t in self._get_float_array('timestamps'):
            position = self.position(t)
            orientation = self.orientation(t)
            rows.append([int(t / 1e-9)] + position.tolist() + [orientation[3]] + orientation[:3].tolist())
        with open(csv_path, 'w') as f:
            writer = csv.writer(f)
            writer.writerows(rows)

    def to_txt_file(self, file_path: Union[Path, str], data_to_column: Union[List[int], None] = None):
        """
        Writes the path data to a space-separated text file. This is the inverse
        of :meth:`from_txt`.

        ``data_to_column`` specifies the output column index for each of the 8
        data fields (in this fixed order): timestamp, x, y, z, qw, qx, qy, qz.
        For example, the default ``[0, 1, 2, 3, 4, 5, 6, 7]`` produces::

            timestamp x y z qw qx qy qz

        Set to None to use the default ``[0, 1, 2, 3, 4, 5, 6, 7]``.

        Args:
            file_path (Path | str): Path to the output text file.
            data_to_column (list[int] | None): Maps each data field to its output
                column index. Must be a permutation of ``[0, 1, 2, 3, 4, 5, 6, 7]``.

        Raises:
            ValueError: If the output file already exists.
        """

        # Default column ordering
        if data_to_column is None:
            data_to_column = [0, 1, 2, 3, 4, 5, 6, 7]
        else:
            assert np.all(np.array(data_to_column) >= 0)
            assert len(data_to_column) == 8

        # Check that file path doesn't already exist
        out_path = Path(file_path)
        if os.path.exists(out_path):
            raise ValueError(f"Output file already exists: {out_path}")

        # setup tqdm
        pbar = tqdm.tqdm(total=None, desc="Saving to txt... ", unit=" frames")

        with open(out_path, 'w') as f:
            for i in range(len(self.timestamps)):
                row = [''] * 8
                row[data_to_column[0]] = str(self.timestamps[i])
                row[data_to_column[1]] = str(self.positions[i][0])
                row[data_to_column[2]] = str(self.positions[i][1])
                row[data_to_column[3]] = str(self.positions[i][2])
                row[data_to_column[4]] = str(self.orientations[i][3])  # qw
                row[data_to_column[5]] = str(self.orientations[i][0])  # qx
                row[data_to_column[6]] = str(self.orientations[i][1])  # qy
                row[data_to_column[7]] = str(self.orientations[i][2])  # qz
                f.write(' '.join(row) + '\n')
                pbar.update(1)

    def to_tum(self, file_path: Union[Path, str]):
        """
        Writes the path data to a TUM RGB-D dataset trajectory format text file.

        Each row contains 8 space-separated values::

            timestamp x y z q_x q_y q_z q_w

        where ``timestamp`` is in seconds and the orientation quaternion is in
        ``(x, y, z, w)`` order.

        Args:
            file_path (Path | str): Path to the output text file.

        Raises:
            ValueError: If the output file already exists.
        """
        # TUM order: ts x y z qx qy qz qw
        # data fields (ts, x, y, z, qw, qx, qy, qz) → columns (0, 1, 2, 3, 7, 4, 5, 6)
        self.to_txt_file(file_path, data_to_column=[0, 1, 2, 3, 7, 4, 5, 6])

    def to_OdometryData(self, new_frame_id: str, new_child_frame_id: str):
        """ 
        Returns an OdometryData object for this class. 

        Parameters:
            new_frame_id: The new frame ID to assign to the OdometryData object. 
            new_child_frame_id: The new child frame ID to assign to the OdometryData object.
        """

        from .OdometryData import OdometryData
        return OdometryData(frame_id=new_frame_id,
                            child_frame_id=new_child_frame_id,
                            timestamps=self.timestamps,
                            positions=self.positions,
                            orientations=self.orientations,
                            frame=self.frame)

    def to_evo(self) -> PoseTrajectory3D:
        """
        Returns an evo PoseTrajectory3D object for this class.

        Returns:
            PoseTrajectory3D: Trajectory with positions, orientations (wxyz), and timestamps.
        """

        orientations_wxyz = dec_arr_to_float_arr(self.orientations[:, [3, 0, 1, 2]])
        return PoseTrajectory3D(positions_xyz=dec_arr_to_float_arr(self.positions), 
                                orientations_quat_wxyz=orientations_wxyz,
                                timestamps=dec_arr_to_float_arr(self.timestamps))
    
    # =========================================================================
    # ======================= Multi PathData Methods ========================== 
    # ========================================================================= 

    @staticmethod
    def make_start_and_end_times_match(est: list[PathData], gt: list[PathData]) -> Tuple[list[PathData], list[PathData]]:
        """ 
        For pairs of lists of PathData objects, extract each pair by index and 
        ensure that the first and last timestamps match by extending the data
        as necessary at the start and end with duplicate values. Used for evaluation
        purposes.
        
        Mimics the behavior found in ROMAN's (https://github.com/lunarlab-gatech/roman) evaluation scripts.

        Parameters:
            est: List of PathData objects that represent estimated paths.
            gt: List of PathData objects that represent ground truth paths.
        """

        # Copy the PathData objects so we don't modify the originals
        est = copy.deepcopy(est)
        gt = copy.deepcopy(gt)

        # Check that the lists are the same length
        if len(est) == 0 or len(gt) == 0 or len(est) != len(gt):
            raise ValueError("est and gt lists must be non-empty and of the same length!")

        # For each pair of PathData objects
        for est_i, gt_i in zip(est, gt):

            # Adjust start times
            if est_i.timestamps[0] < gt_i.timestamps[0]:
                gt_i.timestamps = np.concatenate(([est_i.timestamps[0]], gt_i.timestamps))
                gt_i.positions = np.concatenate(([gt_i.positions[0]], gt_i.positions))
                gt_i.orientations = np.concatenate(([gt_i.orientations[0]], gt_i.orientations))
            elif est_i.timestamps[0] > gt_i.timestamps[0]:
                est_i.timestamps = np.concatenate(([gt_i.timestamps[0]], est_i.timestamps))
                est_i.positions = np.concatenate(([est_i.positions[0]], est_i.positions))
                est_i.orientations = np.concatenate(([est_i.orientations[0]], est_i.orientations))

            # Adjust end times
            if est_i.timestamps[-1] < gt_i.timestamps[-1]:
                est_i.timestamps = np.concatenate((est_i.timestamps, [gt_i.timestamps[-1]]))
                est_i.positions = np.concatenate((est_i.positions, [est_i.positions[-1]]))
                est_i.orientations = np.concatenate((est_i.orientations, [est_i.orientations[-1]]))
            elif est_i.timestamps[-1] > gt_i.timestamps[-1]:
                gt_i.timestamps = np.concatenate((gt_i.timestamps, [est_i.timestamps[-1]]))
                gt_i.positions = np.concatenate((gt_i.positions, [gt_i.positions[-1]]))
                gt_i.orientations = np.concatenate((gt_i.orientations, [gt_i.orientations[-1]]))
        
        # Return the modified lists
        return est, gt

    @staticmethod
    def concatenate_PathData(path_data_objs: list[PathData]) -> PathData:
        """
        Combines multiple PathData objects into a single PathData object. In doing so,
        will shift the timestamps of each subsequent PathData so that their data starts
        one second after the previous PathData ends. Also assumes the frame_id and frame
        of the first PathData object for final PathData object.

        Mimics the behavior found in ROMAN's (https://github.com/lunarlab-gatech/roman) evaluation scripts.

        Args:
            path_data_objs: List of PathData objects to concatenate. A single-element
                list is returned directly (nothing to join end-to-end).

        Returns:
            PathData: A single PathData with all trajectories joined end-to-end.

        Raises:
            ValueError: If the list is empty.
        """

        if len(path_data_objs) == 0:
            raise ValueError("path_data_objs list is empty!")
        if len(path_data_objs) == 1:
            return path_data_objs[0]

        # NOTE: Assumes the frame_id and frame of the first object
        frame_id = path_data_objs[0].frame_id
        frame = path_data_objs[0].frame

        # Create all empty arrays to hold concatenated data
        all_timestamps = np.zeros((0,), dtype=Decimal)
        all_positions = np.zeros((0, 3), dtype=Decimal)
        all_orientations = np.zeros((0, 4), dtype=Decimal)

        # For each PathData object
        for i, path_data in enumerate(path_data_objs):

            # If not first PathData, shift timestamps
            if i == 0:
                shifted_timestamps = path_data.timestamps
            else:
                shifted_timestamps = path_data.timestamps - path_data.timestamps[0] + all_timestamps[-1] + 1

            # Concatentate data
            all_timestamps = np.concatenate((all_timestamps, shifted_timestamps), axis=0)
            all_positions = np.concatenate((all_positions, path_data.positions), axis=0)
            all_orientations = np.concatenate((all_orientations, path_data.orientations), axis=0)

        return PathData(frame_id, all_timestamps, all_positions, all_orientations, frame)
    
    @staticmethod
    def seperate_PathData(original_PathDatas: list[PathData], merged_PathData: PathData,
                          merged_PathData_paired: Union[PathData, None] = None
                          ) -> Union[list[PathData], Tuple[list[PathData], list[PathData]]]:
        """
        Inverse of concatenate_PathData(); needs the original objects to know the timestamps
        that each trajectory is found on.

        If merged_PathData_paired is given, it must be row-aligned with merged_PathData
        (index i in one corresponds to index i in the other) but need not share exact
        timestamp values per row -- e.g. the gt/est outputs of align_and_calculate_traj_errors,
        where associate_trajectories only matches within a tolerance and can produce duplicate
        timestamps. Each segment is then cropped by one shared row mask (computed from
        merged_PathData's timestamps, applied via crop_data_by_mask) to both sides, rather
        than cropping each side independently by its own timestamps -- the latter can select
        a different number of rows on either side of a segment boundary and desync the pair
        (calculate_traj_errors then fails: "trajectories must have same number of poses").

        Args:
            original_PathDatas: The original PathData objects used during concatenation,
                needed to determine timestamp boundaries.
            merged_PathData: The single merged PathData to split apart.
            merged_PathData_paired: Optional second merged PathData, row-aligned with
                merged_PathData, to split apart in lockstep using the same row mask.

        Returns:
            One PathData per original trajectory, cropped from the merged data; or, if
            merged_PathData_paired is given, a ``(list, paired_list)`` tuple split in lockstep.

        Raises:
            ValueError: If merged_PathData_paired is given but isn't the same length as
                merged_PathData (i.e. not row-aligned).
        """

        if merged_PathData_paired is not None and len(merged_PathData.timestamps) != len(merged_PathData_paired.timestamps):
            raise ValueError("merged_PathData and merged_PathData_paired must be row-aligned (same length)!")

        # Calculate the start and end times for the beginning of each robots data
        start_times: list[float] = []
        end_times: list[float] = []
        for i in range(len(original_PathDatas)):
            pd: PathData = original_PathDatas[i]
            if i == 0:
                start_times.append(pd.timestamps[0])
                end_times.append(pd.timestamps[-1])
            else:
                start_times.append(end_times[-1] + 1)
                end_times.append(pd.timestamps[-1] - pd.timestamps[0] + end_times[-1] + 1)

        # Reduce trajectories to the time range that covers each robot, using one mask (from
        # merged_PathData) applied to both sides when paired, then restore original timestamps
        out_list: list[PathData] = []
        out_list_paired: list[PathData] = []
        for i in range(len(original_PathDatas)):
            mask: np.ndarray = (merged_PathData.timestamps >= Decimal(start_times[i])) & (merged_PathData.timestamps <= Decimal(end_times[i]))
            offset: Decimal = Decimal(start_times[i]) - original_PathDatas[i].timestamps[0] if i > 0 else Decimal(0)
            for merged, lst in ((merged_PathData, out_list), (merged_PathData_paired, out_list_paired)):
                merged: Union[PathData, None]
                lst: list[PathData]
                if merged is None:
                    continue
                pd: PathData = copy.deepcopy(merged)
                pd.crop_data_by_mask(mask)
                pd.timestamps = pd.timestamps - offset
                lst.append(pd)

        return (out_list, out_list_paired) if merged_PathData_paired is not None else out_list
    
    @staticmethod
    def align(gt_path: PathData, est_path: PathData, max_diff: float) -> Tuple[PathData, PathData]:
        """
        Time-syncs gt_path and est_path (via evo's associate_trajectories) and
        aligns the synced est trajectory onto the synced gt trajectory.

        Args:
            gt_path: Ground truth trajectory.
            est_path: Estimated trajectory to align onto gt_path.
            max_diff: Maximum absolute time difference allowed between
                associated timestamps.

        Returns:
            Tuple[PathData, PathData]: ``(est_path_align, gt_path_synced)``.
            ``est_path_align`` is the estimated trajectory, trimmed to the
            timestamps matched against gt_path and rigidly aligned (rotation
            + translation, no scale correction) onto ``gt_path_synced``.
            ``gt_path_synced`` is the ground truth trajectory trimmed to
            those same matched timestamps. These two outputs are a matched
            pair and must be passed together to ``calculate_traj_errors``.
            Duplicate timestamps (which can arise from ``associate_trajectories``)
            are kept as-is in both outputs, rather than pruned, so that
            ``est_path_align`` and ``gt_path_synced`` always have the same
            number of rows.
        """

        gt_traj, est_traj_align, _ = PathData.sync_and_align_evo(gt_path, est_path, max_diff)

        # Convert the aligned trajectory data back to PathData objects. Duplicate
        # timestamps are kept as-is (prune_duplicates=False) so that est_path_align
        # and gt_path_synced stay in lockstep -- pruning independently on each side
        # can silently or loudly desync their row counts (see calculate_traj_errors).
        est_path_align = PathData.from_evo(est_traj_align, est_path.frame_id, est_path.frame, prune_duplicates=False)
        gt_path_synced = PathData.from_evo(gt_traj, gt_path.frame_id, gt_path.frame, prune_duplicates=False)
        return est_path_align, gt_path_synced

    @staticmethod
    def compute_alignment(gt_path: PathData, est_path: PathData, max_diff: float) -> np.ndarray:
        """
        Computes the rigid transform (rotation + translation, no scale) that ``align`` applies to est_path, fit on
        the poses time-synced against gt_path, so it can be applied with ``apply_transformation_left_side`` to
        est_path or to any other trajectory in est_path's frame.

        Args:
            gt_path: Ground truth trajectory.
            est_path: Estimated trajectory to align onto gt_path.
            max_diff: Maximum absolute time difference allowed between associated timestamps.

        Returns:
            np.ndarray: 4x4 pose of est_path's frame in gt_path's frame.
        """
        _, _, T = PathData.sync_and_align_evo(gt_path, est_path, max_diff)
        return T

    @staticmethod
    def sync_and_align_evo(gt_path: PathData, est_path: PathData,
                           max_diff: float) -> Tuple[PoseTrajectory3D, PoseTrajectory3D, np.ndarray]:
        """
        Time-syncs gt_path and est_path (via evo's associate_trajectories) and rigidly aligns the synced est
        trajectory onto the synced gt trajectory, as evo trajectories.

        Args:
            gt_path: Ground truth trajectory.
            est_path: Estimated trajectory to align onto gt_path.
            max_diff: Maximum absolute time difference allowed between associated timestamps.

        Returns:
            Tuple[PoseTrajectory3D, PoseTrajectory3D, np.ndarray]: ``(gt_traj_synced, est_traj_align, T)``, where
            T is the 4x4 transform that was applied to the synced est trajectory.
        """
        gt_traj, est_traj = sync.associate_trajectories(gt_path.to_evo(), est_path.to_evo(), max_diff=max_diff)
        est_traj_align: PoseTrajectory3D = copy.deepcopy(est_traj)
        r_a, t_a, _ = est_traj_align.align(gt_traj, correct_scale=False, correct_only_scale=False)
        T = np.eye(4)
        T[:3, :3] = r_a
        T[:3, 3] = t_a
        return gt_traj, est_traj_align, T

    @staticmethod
    def calculate_traj_errors(gt_path_synced: PathData, est_path_align: PathData,
                              rpe_delta: float = 1.0, rpe_delta_unit: Unit = Unit.frames) -> PathDataAlignResult:
        """
        Calculates a variety of trajectory error metrics (APE and RPE, via
        the evo library) between a ground truth and an aligned estimated
        trajectory.

        Requires: gt_path_synced and est_path_align must be the two outputs
        of ``align()`` (in the order ``est_path_align, gt_path_synced =
        align(...)``), not arbitrary PathData objects. They must already be
        time-synced (same length, matched timestamps) and rigidly aligned to
        each other -- this function does not perform any syncing or
        alignment itself, it only computes error metrics between the poses
        at corresponding indices.

        Args:
            gt_path_synced: Ground truth trajectory, synced to est_path_align
                by ``align()``.
            est_path_align: Estimated trajectory, aligned onto
                gt_path_synced by ``align()``.
            rpe_delta: Step size between the pose pairs used for RPE (Relative
                Pose Error). Does not affect APE. Defaults to ``1.0``.
            rpe_delta_unit: Unit of ``rpe_delta`` (e.g. ``Unit.frames`` for
                consecutive poses, ``Unit.meters`` for a fixed travelled
                distance, ``Unit.seconds`` for a fixed time interval).
                Defaults to ``Unit.frames``.

        Returns:
            PathDataAlignResult: Error metrics, with ``.APE``/``.RPE``, each
            broken down by ``PoseRelation`` (e.g. ``.translation_part``),
            each holding the summary statistics (e.g. ``.rmse``, ``.mean``, ``.max``).
        """

        # Convert from PathData object to PoseTrajectory3D (evo)
        gt_traj: PoseTrajectory3D = gt_path_synced.to_evo()
        est_traj_align: PoseTrajectory3D = est_path_align.to_evo()
        return PathData.calculate_traj_errors_evo(gt_traj, est_traj_align, rpe_delta, rpe_delta_unit)

    @staticmethod
    def calculate_traj_errors_evo(gt_traj: PoseTrajectory3D, est_traj_align: PoseTrajectory3D,
                                  rpe_delta: float = 1.0, rpe_delta_unit: Unit = Unit.frames) -> PathDataAlignResult:
        """
        Same as ``calculate_traj_errors``, but on the evo trajectories themselves (e.g. the first two outputs of
        ``sync_and_align_evo``). Skipping the PathData round trip keeps the aligned poses exactly as evo computed
        them, whereas rebuilding them from positions and quaternions changes their last bits.

        Args:
            gt_traj: Ground truth trajectory, synced to est_traj_align.
            est_traj_align: Estimated trajectory, aligned onto gt_traj.
            rpe_delta: Step size between the pose pairs used for RPE. Does not affect APE. Defaults to ``1.0``.
            rpe_delta_unit: Unit of ``rpe_delta``. Defaults to ``Unit.frames``.

        Returns:
            PathDataAlignResult: Error metrics, with ``.APE``/``.RPE`` broken down by ``PoseRelation``.
        """

        path_pair: Tuple[PoseTrajectory3D, PoseTrajectory3D] = (gt_traj, est_traj_align)

        # Calculate various error metrics using evo, including APE and RPE
        all_pose_relations: List[metrics.PoseRelation] = [metrics.PoseRelation.full_transformation, # dimensionless
                                                          metrics.PoseRelation.translation_part, # meters
                                                          metrics.PoseRelation.rotation_part, # dimensionless
                                                          metrics.PoseRelation.rotation_angle_deg, # degrees
                                                          metrics.PoseRelation.rotation_angle_rad, # radians
                                                          metrics.PoseRelation.point_distance, # meters
                                                          metrics.PoseRelation.point_distance_error_ratio] # percent
        all_statistic_types: List[metrics.StatisticsType] = [metrics.StatisticsType.rmse,
                                                             metrics.StatisticsType.mean,
                                                             metrics.StatisticsType.median,
                                                             metrics.StatisticsType.std,
                                                             metrics.StatisticsType.min,
                                                             metrics.StatisticsType.max,
                                                             metrics.StatisticsType.sse]
        all_metrics: List = [metrics.APE, metrics.RPE]
        dict_all_results: dict = {}
        for metric in all_metrics:
            dict_metric: dict = {}

            for pose_relation in all_pose_relations:
                dict_relation: dict = {}

                # Skip uncompatible relation with metric
                if metric is metrics.APE and pose_relation == metrics.PoseRelation.point_distance_error_ratio:
                    continue

                path_pair_copied = copy.deepcopy(path_pair)
                if metric is metrics.RPE:
                    metric_with_relation: metrics.PE = metric(pose_relation, delta=rpe_delta, delta_unit=rpe_delta_unit)
                else:
                    metric_with_relation: metrics.PE = metric(pose_relation)
                metric_with_relation.process_data(path_pair_copied)

                for stat in all_statistic_types:
                    final_stat: float = metric_with_relation.get_statistic(stat)
                    dict_relation[stat.name] = final_stat

                dict_metric[pose_relation.name] = TrajErrorStatistics(**dict_relation)

            dict_all_results[metric.__name__] = PoseRelationErrors(**dict_metric)
        return PathDataAlignResult(**dict_all_results)

    @staticmethod
    def align_and_calculate_traj_errors(gt_path: PathData, est_path: PathData, max_diff: float, visualize: bool = False,
            axes_length: Union[float, list[float]] = 10.0, axes_interval: Union[int, list[int]] = 1000,
            rpe_delta: float = 1.0, rpe_delta_unit: Unit = Unit.frames) -> Tuple[PathDataAlignResult, PathData, PathData]:
        """
        Utilizing the evo library, calculates a variety of trajectory error metrics
        and returns them as a PathDataAlignResult. Also returns aligned PathData objects.

        Parameters:
            max_diff: maximum absolute time difference allowed between associated timestamps
            visualize: If true, will show a 3D plot of the aligned trajectories.
            axes_length: Same as in visualize() method.
            axes_interval: Same as in visualize() method.
            rpe_delta: Step size between the pose pairs used for RPE. Does not
                affect APE. Forwarded to ``calculate_traj_errors``. Defaults to ``1.0``.
            rpe_delta_unit: Unit of ``rpe_delta`` (e.g. ``Unit.frames``,
                ``Unit.meters``, ``Unit.seconds``). Forwarded to
                ``calculate_traj_errors``. Defaults to ``Unit.frames``.
        """

        est_path_align, gt_path_synced = PathData.align(gt_path, est_path, max_diff)
        dict_all_results = PathData.calculate_traj_errors(gt_path_synced, est_path_align,
                                                           rpe_delta=rpe_delta, rpe_delta_unit=rpe_delta_unit)
        if visualize:
            gt_path_synced.visualize_3D([est_path_align], ['Ground Truth', 'Estimated (Aligned)'],
                              axes_interval=axes_interval, axes_length=axes_length)
        return dict_all_results, est_path_align, gt_path_synced

    @staticmethod
    def crop_to_matched(data1: PathData, data2: PathData, tolerance: Decimal) -> None:
        """
        Crop two PathData objects in place so only mutually-matched entries
        remain.

        Args:
            data1: The first PathData object, cropped in place.
            data2: The second PathData object, cropped in place.
            tolerance: Maximum allowed absolute time difference between
                matched timestamps.

        Raises:
            NotImplementedError: Always; must be overridden with real logic.
        """
        raise NotImplementedError("This method needs to be overwritten by the child Data class!")