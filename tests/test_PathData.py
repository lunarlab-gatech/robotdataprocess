import matplotlib
matplotlib.use('Agg')

from copy import deepcopy
from decimal import Decimal
import numpy as np
import os
from pathlib import Path
from robotdataprocess.utils.conversion_utils import col_to_dec_arr
from robotdataprocess.data_types.LoopClosureData.LoopClosureData import LoopClosureData
from robotdataprocess.data_types.LoopClosureData.LoopClosureDataResult import LoopClosureDataResult
from robotdataprocess.data_types.OdometryData import OdometryData, CoordinateFrame
from robotdataprocess.data_types.PathData import PathData
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt
import tempfile
from test_utils import pdf_font_types
import unittest
import unittest.mock

@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestPathData(unittest.TestCase):

    def test_calculate_trajectory_errors(self):
        """ Verify via regression test on a couple calculated metrics. """

        # Load the poseData files
        file_path = Path(__file__).parent / 'files' / 'test_PathData' / 'test_calculate_trajectory_errors'
        gt_data = OdometryData.from_csv(file_path / 'poseGT.csv', "world", "robot", CoordinateFrame.FLU, True, None)
        est_data = OdometryData.from_csv(file_path / 'poseEst.csv', "world", "robot", CoordinateFrame.FLU, True, None)

        # Calculate all metrics
        result, _, _ = PathData.align_and_calculate_traj_errors(gt_data, est_data, max_diff=0.1)
        
        # Make sure the values match what we expect
        np.testing.assert_almost_equal(result.APE.translation_part.rmse, 0.43900241699624326, 12)
        np.testing.assert_almost_equal(result.APE.translation_part.max, 0.5769000332405032, 12)
        np.testing.assert_almost_equal(result.APE.rotation_angle_deg.mean, 35.1468632257006, 12)

        # TODO: Write test cases to verify that RPE metrics are good.

    def test_to_OdometryData(self):

        # Create a PathData object
        ts_expected = np.array([0.0, 1.0, 2.0], dtype=object)
        pos_expected = np.array([[0.0, 0.0, 0.0],
                                 [1.0, 0.0, 0.0],
                                 [2.0, 0.0, 0.0]], dtype=object)
        ori_expected = np.array([[1.0, 0.0, 0.0, 0.0],
                                 [0.7071, 0.0, 0.7071, 0.0],
                                 [0.0, 0.0, 1.0, 0.0]], dtype=object)
        path_data = PathData(
            frame_id="robot",
            timestamps=ts_expected,
            positions=pos_expected,
            orientations=ori_expected,
            frame=CoordinateFrame.FLU
        )

        # Convert to OdometryData
        odom_data = path_data.to_OdometryData('world', 'robot')

        # Verify values
        np.testing.assert_array_equal(odom_data.timestamps, col_to_dec_arr(ts_expected))
        np.testing.assert_array_equal(odom_data.positions, col_to_dec_arr(pos_expected))
        np.testing.assert_array_equal(odom_data.orientations, col_to_dec_arr(ori_expected))
        np.testing.assert_equal(odom_data.frame_id, 'world')
        np.testing.assert_equal(odom_data.child_frame_id, 'robot')
        np.testing.assert_equal(odom_data.frame, CoordinateFrame.FLU)

    def _make_path_data(self):
        return PathData(
            frame_id="world",
            timestamps=np.array([1.0, 2.0, 3.0], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=object),
            orientations=np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=object),
            frame=CoordinateFrame.FLU,
        )

    def test_eq(self):
        p1 = self._make_path_data()
        p2 = deepcopy(p1)
        self.assertEqual(p1, p2)

        # frame_id differs
        p = deepcopy(p1); p.frame_id = "other"
        self.assertNotEqual(p1, p)

        # timestamps differ
        p = deepcopy(p1); p.timestamps[0] = Decimal("9.0")
        self.assertNotEqual(p1, p)

        # positions differ
        p = deepcopy(p1); p.positions[0, 0] = Decimal("99.0")
        self.assertNotEqual(p1, p)

        # orientations differ
        p = deepcopy(p1); p.orientations[0, 0] = Decimal("0.5")
        self.assertNotEqual(p1, p)

        # frame differs
        p = deepcopy(p1); p.frame = CoordinateFrame.NED
        self.assertNotEqual(p1, p)

        # different type (OdometryData vs PathData) is not equal
        odom = OdometryData(
            frame_id=p1.frame_id, child_frame_id="base_link",
            timestamps=p1.timestamps, positions=p1.positions,
            orientations=p1.orientations, frame=p1.frame,
        )
        self.assertNotEqual(p1, odom)

    def test_make_start_and_end_times_match(self):
        # Create two PathData objects with non-matching start and end times
        path1 = PathData(
            frame_id="robot",
            timestamps=np.array([0.0, 1.0, 2.0], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0],
                                [1.0, 0.0, 0.0],
                                [2.0, 0.0, 0.0]], dtype=object),
            orientations=np.array([[1.0, 0.0, 0.0, 0.0],
                                   [1.0, 0.0, 0.0, 0.0],
                                   [1.0, 0.0, 0.0, 0.0]], dtype=object),
            frame=CoordinateFrame.FLU
        )
        path2 = PathData(
            frame_id="robot",
            timestamps=np.array([1.0, 2.0, 3.0], dtype=object),
            positions=np.array([[0.0, 0.0, 1.0],
                                [0.0, 1.0, 0.0],
                                [0.0, 2.0, 0.0]], dtype=object),
            orientations=np.array([[0.0, 0.0, 0.0, 1.0],
                                   [0.0, 0.0, 0.0, 1.0],
                                   [0.0, 0.0, 0.0, 1.0]], dtype=object),
            frame=CoordinateFrame.FLU
        )

        # Make their start and end times match
        path1_matched, path2_matched = PathData.make_start_and_end_times_match([path1], [path2])
        path1_matched = path1_matched[0]
        path2_matched = path2_matched[0]

        # Ensure that the start and end times now match
        self.assertEqual(path1_matched.timestamps[0], path2_matched.timestamps[0])
        self.assertEqual(path1_matched.timestamps[-1], path2_matched.timestamps[-1])
        self.assertEqual(len(path1_matched.timestamps), 4)
        self.assertEqual(len(path2_matched.timestamps), 4)

        # Check that the data is properly set for both as well
        np.testing.assert_array_equal(path1_matched.timestamps, np.array([0.0, 1.0, 2.0, 3.0], dtype=object))
        np.testing.assert_array_equal(path1_matched.positions, np.array([[0.0, 0.0, 0.0],
                                                                        [1.0, 0.0, 0.0],
                                                                        [2.0, 0.0, 0.0],
                                                                        [2.0, 0.0, 0.0]], dtype=object))
        np.testing.assert_array_equal(path1_matched.orientations, np.array([[1.0, 0.0, 0.0, 0.0],
                                                                           [1.0, 0.0, 0.0, 0.0],
                                                                           [1.0, 0.0, 0.0, 0.0],
                                                                           [1.0, 0.0, 0.0, 0.0]], dtype=object))

        np.testing.assert_array_equal(path2_matched.timestamps, np.array([0.0, 1.0, 2.0, 3.0], dtype=object))
        np.testing.assert_array_equal(path2_matched.positions, np.array([[0.0, 0.0, 1.0],
                                                                        [0.0, 0.0, 1.0],
                                                                        [0.0, 1.0, 0.0],
                                                                        [0.0, 2.0, 0.0]], dtype=object))
        np.testing.assert_array_equal(path2_matched.orientations, np.array([[0.0, 0.0, 0.0, 1.0],
                                                                           [0.0, 0.0, 0.0, 1.0],
                                                                           [0.0, 0.0, 0.0, 1.0],
                                                                           [0.0, 0.0, 0.0, 1.0]], dtype=object))
        
        # Test the method for the other way around
        path2_matched, path1_matched = PathData.make_start_and_end_times_match([path2], [path1])
        path1_matched = path1_matched[0]
        path2_matched = path2_matched[0]
        self.assertEqual(path1_matched.timestamps[0], path2_matched.timestamps[0])
        self.assertEqual(path1_matched.timestamps[-1], path2_matched.timestamps[-1])
        self.assertEqual(len(path1_matched.timestamps), 4)
        self.assertEqual(len(path2_matched.timestamps), 4)
        np.testing.assert_array_equal(path1_matched.timestamps, np.array([0.0, 1.0, 2.0, 3.0], dtype=object))
        np.testing.assert_array_equal(path1_matched.positions, np.array([[0.0, 0.0, 0.0],
                                                                        [1.0, 0.0, 0.0],
                                                                        [2.0, 0.0, 0.0],
                                                                        [2.0, 0.0, 0.0]], dtype=object))
        np.testing.assert_array_equal(path1_matched.orientations, np.array([[1.0, 0.0, 0.0, 0.0],
                                                                           [1.0, 0.0, 0.0, 0.0],
                                                                           [1.0, 0.0, 0.0, 0.0],
                                                                           [1.0, 0.0, 0.0, 0.0]], dtype=object))

        np.testing.assert_array_equal(path2_matched.timestamps, np.array([0.0, 1.0, 2.0, 3.0], dtype=object))
        np.testing.assert_array_equal(path2_matched.positions, np.array([[0.0, 0.0, 1.0],
                                                                        [0.0, 0.0, 1.0],
                                                                        [0.0, 1.0, 0.0],
                                                                        [0.0, 2.0, 0.0]], dtype=object))
        np.testing.assert_array_equal(path2_matched.orientations, np.array([[0.0, 0.0, 0.0, 1.0],
                                                                           [0.0, 0.0, 0.0, 1.0],
                                                                           [0.0, 0.0, 0.0, 1.0],
                                                                           [0.0, 0.0, 0.0, 1.0]], dtype=object))

        
    def test_to_evo_and_from_evo(self):
        path = PathData(
            frame_id="robot",
            timestamps=np.array([1.0, 2.0, 3.0], dtype=object),
            positions=np.array([[1.0, 1.0, 1.0],
                                [1.0, 2.0, 1.0],
                                [1.0, 2.0, 2.0]], dtype=object),
            orientations=np.array([[0.0, 0.0, 0.0, 1.0],
                                   [0.0, 0.0, 1.0, 0.0],
                                   [0.0, 1.0, 0.0, 0.0]], dtype=object),
            frame=CoordinateFrame.FLU)

        evo_traj = path.to_evo()

        np.testing.assert_array_equal(evo_traj.timestamps, path.timestamps)
        np.testing.assert_array_equal(evo_traj.positions_xyz, path.positions)
        np.testing.assert_array_equal(evo_traj.orientations_quat_wxyz, path.orientations[:, [3, 0, 1, 2]])
        path_converted = PathData.from_evo(evo_traj, "robot", CoordinateFrame.FLU)

        np.testing.assert_array_equal(path.timestamps, path_converted.timestamps)
        np.testing.assert_array_equal(path.positions, path_converted.positions)
        np.testing.assert_array_equal(path.orientations, path_converted.orientations)
        self.assertEqual(path.frame_id, path_converted.frame_id)
        self.assertEqual(path.frame, path_converted.frame)

    def test_from_evo(self):
        from evo.core.trajectory import PoseTrajectory3D

        timestamps = np.array([1.0, 2.0, 2.0, 3.0])
        positions  = np.array([[0.1, 0.2, 0.3],
                                [1.1, 2.2, 3.3],
                                [1.1, 2.2, 3.3],   # exact duplicate of index 1
                                [4.4, 5.5, 6.6]])
        # orientations in wxyz (normalized, non-trivial)
        orientations_wxyz = np.array([[1.0,  0.0,  0.0,  0.0],
                                      [0.5,  0.5,  0.5,  0.5],
                                      [0.5,  0.5,  0.5,  0.5],   # exact duplicate of index 1
                                      [0.0,  0.0,  0.0,  1.0]])

        # Identical duplicate should be silently removed
        traj = PoseTrajectory3D(positions_xyz=positions, orientations_quat_wxyz=orientations_wxyz, timestamps=timestamps)
        result = PathData.from_evo(traj, "map", CoordinateFrame.FLU)
        self.assertEqual(result.len(), 3)
        np.testing.assert_array_equal(result.timestamps, np.array([1.0, 2.0, 3.0]))

        # Position differs by 1e-8 at duplicate timestamp → must raise
        positions_bad_pos = positions.copy()
        positions_bad_pos[2, 0] += 1e-8
        traj_bad_pos = PoseTrajectory3D(positions_xyz=positions_bad_pos,
                                        orientations_quat_wxyz=orientations_wxyz,
                                        timestamps=timestamps)
        with self.assertRaises(ValueError):
            PathData.from_evo(traj_bad_pos, "map", CoordinateFrame.FLU)

        # Orientation differs by 1e-8 at duplicate timestamp → must raise
        orientations_bad_ori = orientations_wxyz.copy()
        orientations_bad_ori[2, 1] += 1e-8
        traj_bad_ori = PoseTrajectory3D(positions_xyz=positions,
                                        orientations_quat_wxyz=orientations_bad_ori,
                                        timestamps=timestamps)
        with self.assertRaises(ValueError):
            PathData.from_evo(traj_bad_ori, "map", CoordinateFrame.FLU)

    def test_from_evo_prune_duplicates_false(self):
        from evo.core.trajectory import PoseTrajectory3D

        timestamps = np.array([1.0, 2.0, 2.0, 3.0])
        positions  = np.array([[0.1, 0.2, 0.3],
                                [1.1, 2.2, 3.3],
                                [1.2, 2.3, 3.4],   # mismatched duplicate of index 1
                                [4.4, 5.5, 6.6]])
        orientations_wxyz = np.array([[1.0,  0.0,  0.0,  0.0],
                                      [0.5,  0.5,  0.5,  0.5],
                                      [0.5,  0.5,  0.5,  0.4],   # mismatched duplicate of index 1
                                      [0.0,  0.0,  0.0,  1.0]])

        # With prune_duplicates=False, mismatched duplicate timestamps must NOT
        # raise, and all rows must be kept as-is.
        traj = PoseTrajectory3D(positions_xyz=positions, orientations_quat_wxyz=orientations_wxyz, timestamps=timestamps)
        result = PathData.from_evo(traj, "map", CoordinateFrame.FLU, prune_duplicates=False)
        self.assertEqual(result.len(), 4)
        np.testing.assert_array_equal(result.timestamps, timestamps)

        # from_evo() then to_evo() must reproduce the original PoseTrajectory3D exactly.
        traj_round_trip = result.to_evo()
        np.testing.assert_array_equal(traj_round_trip.timestamps, traj.timestamps)
        np.testing.assert_array_equal(traj_round_trip.positions_xyz, traj.positions_xyz)
        np.testing.assert_array_equal(traj_round_trip.orientations_quat_wxyz, traj.orientations_quat_wxyz)

    def test_concatenate_PathData(self):

        # Create two PathData objects
        path1 = PathData(
            frame_id="robot",
            timestamps=np.array([10.1, 11.1, 12.1], dtype=object),
            positions=np.array([[0.0, 4.0, 6.8],
                                [1.0, 4.0, 6.8],
                                [2.0, 4.0, 6.8]], dtype=object),
            orientations=np.array([[0.0, 0.0, 0.0, 1.0],
                                   [0.0, 0.0, 1.0, 0.0],
                                   [0.0, 0.0, 1.0, 0.0]], dtype=object),
            frame=CoordinateFrame.FLU)
        path2 = PathData(
            frame_id="robot2",
            timestamps=np.array([1.1, 2.1, 4.1], dtype=object),
            positions=np.array([[3.0, 4.0, 6.8],
                                [4.0, 4.0, 6.8],
                                [5.0, 4.0, 6.8]], dtype=object),
            orientations=np.array([[0.0, 1.0, 0.0, 0.0],
                                   [0.0, 1.0, 0.0, 0.0],
                                   [1.0, 0.0, 0.0, 0.0]], dtype=object),
            frame=CoordinateFrame.ENU)
        
        # Make sure concatenation fails on an empty list
        with self.assertRaises(ValueError):
            PathData.concatenate_PathData([])

        # A single-element list has nothing to join end-to-end, so the same
        # object is returned directly (not a copy)
        self.assertIs(PathData.concatenate_PathData([path1]), path1)

        # Concatenate the PathData objects
        concatenated_path = PathData.concatenate_PathData([path1, path2])

        # Verify the concatenated values
        expected_id = "robot"
        expected_timestamps = np.array([10.1, 11.1, 12.1, 13.1, 14.1, 16.1], dtype=object)
        expected_positions = np.array([[0.0, 4.0, 6.8],
                                       [1.0, 4.0, 6.8],
                                       [2.0, 4.0, 6.8],
                                       [3.0, 4.0, 6.8],
                                       [4.0, 4.0, 6.8],
                                       [5.0, 4.0, 6.8]], dtype=object)
        expected_orientations = np.array([[0.0, 0.0, 0.0, 1.0],
                                          [0.0, 0.0, 1.0, 0.0],
                                          [0.0, 0.0, 1.0, 0.0],
                                          [0.0, 1.0, 0.0, 0.0],
                                          [0.0, 1.0, 0.0, 0.0],
                                          [1.0, 0.0, 0.0, 0.0]], dtype=object)
        expected_frame = CoordinateFrame.FLU

        self.assertEqual(concatenated_path.frame_id, expected_id)
        np.testing.assert_array_equal(concatenated_path.timestamps, col_to_dec_arr(expected_timestamps))
        np.testing.assert_array_equal(concatenated_path.positions, col_to_dec_arr(expected_positions))
        np.testing.assert_array_equal(concatenated_path.orientations, col_to_dec_arr(expected_orientations))
        self.assertEqual(concatenated_path.frame, expected_frame)

    @unittest.mock.patch('robotdataprocess.data_types.PathData.plt')
    def test_visualize_basic(self, mock_plt):
        """ Test that visualize runs without error (mocked matplotlib). """
        mock_fig = unittest.mock.MagicMock()
        mock_ax = unittest.mock.MagicMock()
        mock_plt.figure.return_value = mock_fig
        mock_fig.add_subplot.return_value = mock_ax

        path1 = PathData(
            frame_id="robot",
            timestamps=np.array([0.0, 1.0, 2.0], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0],
                                [1.0, 0.0, 0.0],
                                [2.0, 0.0, 0.0]], dtype=object),
            orientations=np.array([[0.0, 0.0, 0.0, 1.0],
                                   [0.0, 0.0, 0.0, 1.0],
                                   [0.0, 0.0, 0.0, 1.0]], dtype=object),
            frame=CoordinateFrame.FLU
        )
        path2 = PathData(
            frame_id="robot2",
            timestamps=np.array([0.0, 1.0, 2.0], dtype=object),
            positions=np.array([[0.0, 1.0, 0.0],
                                [1.0, 1.0, 0.0],
                                [2.0, 1.0, 0.0]], dtype=object),
            orientations=np.array([[0.0, 0.0, 0.0, 1.0],
                                   [0.0, 0.0, 0.0, 1.0],
                                   [0.0, 0.0, 0.0, 1.0]], dtype=object),
            frame=CoordinateFrame.FLU
        )

        # Should not raise
        path1.visualize_3D([path2], ['Path1', 'Path2'], axes_length=1.0, axes_interval=1)
        mock_plt.show.assert_called()

    @unittest.mock.patch('robotdataprocess.data_types.PathData.plt')
    def test_visualize_3D_save_path(self, mock_plt):
        """ Test that visualize_3D saves to file when save_path is provided. """
        mock_fig = unittest.mock.MagicMock()
        mock_ax = unittest.mock.MagicMock()
        mock_plt.figure.return_value = mock_fig
        mock_fig.add_subplot.return_value = mock_ax

        path1 = PathData(
            frame_id="robot",
            timestamps=np.array([0.0, 1.0, 2.0], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0],
                                [1.0, 0.0, 0.0],
                                [2.0, 0.0, 0.0]], dtype=object),
            orientations=np.array([[0.0, 0.0, 0.0, 1.0],
                                   [0.0, 0.0, 0.0, 1.0],
                                   [0.0, 0.0, 0.0, 1.0]], dtype=object),
            frame=CoordinateFrame.FLU
        )

        path1.visualize_3D([], ['Path1'], axes_length=1.0, axes_interval=1, save_path='/tmp/test_3d.png')
        mock_plt.savefig.assert_called_once_with('/tmp/test_3d.png')
        mock_plt.show.assert_not_called()
        mock_fig.add_subplot.return_value.clear  # ensure fig closed via plt.close
        mock_plt.close.assert_called_once_with(mock_fig)

    def test_visualize_error_cases(self):
        """ Test that visualize raises errors for mismatched titles, axes_length, axes_interval. """
        path1 = PathData(
            frame_id="robot",
            timestamps=np.array([0.0, 1.0], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0],
                                [1.0, 0.0, 0.0]], dtype=object),
            orientations=np.array([[0.0, 0.0, 0.0, 1.0],
                                   [0.0, 0.0, 0.0, 1.0]], dtype=object),
            frame=CoordinateFrame.FLU
        )

        # Wrong number of titles
        with self.assertRaises(ValueError):
            path1.visualize_3D([], ['Title1', 'Title2'])

    @unittest.mock.patch('robotdataprocess.data_types.PathData.plt')
    def test_visualize_list_axes_params(self, mock_plt):
        """ Test that visualize raises errors for mismatched list sizes of axes_length and axes_interval. """
        mock_fig = unittest.mock.MagicMock()
        mock_ax = unittest.mock.MagicMock()
        mock_plt.figure.return_value = mock_fig
        mock_fig.add_subplot.return_value = mock_ax

        path1 = PathData(
            frame_id="robot",
            timestamps=np.array([0.0, 1.0], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0],
                                [1.0, 0.0, 0.0]], dtype=object),
            orientations=np.array([[0.0, 0.0, 0.0, 1.0],
                                   [0.0, 0.0, 0.0, 1.0]], dtype=object),
            frame=CoordinateFrame.FLU
        )

        # axes_length list wrong size
        with self.assertRaises(ValueError):
            path1.visualize_3D([], ['Title1'], axes_length=[1.0, 2.0])

        # axes_interval list wrong size
        with self.assertRaises(ValueError):
            path1.visualize_3D([], ['Title1'], axes_length=[1.0],axes_interval=[1, 2])

    @unittest.mock.patch('robotdataprocess.data_types.PathData.plt')
    def test_calculate_trajectory_errors_with_visualization(self, mock_plt):
        """ Test the visualize=True path in calculate_trajectory_errors. """
        mock_fig = unittest.mock.MagicMock()
        mock_ax = unittest.mock.MagicMock()
        mock_plt.figure.return_value = mock_fig
        mock_fig.add_subplot.return_value = mock_ax

        file_path = Path(__file__).parent / 'files' / 'test_PathData' / 'test_calculate_trajectory_errors'
        gt_data = OdometryData.from_csv(file_path / 'poseGT.csv', "world", "robot", CoordinateFrame.FLU, True, None)
        est_data = OdometryData.from_csv(file_path / 'poseEst.csv', "world", "robot", CoordinateFrame.FLU, True, None)

        result, _, _ = PathData.align_and_calculate_traj_errors(gt_data, est_data, max_diff=0.1, visualize=True)
        # Verify we still get results
        self.assertIsNotNone(result.APE)
        # Verify matplotlib was invoked
        mock_plt.show.assert_called()

    # =========================================================================
    # ====== Post-refactor tests: moved methods tested on PathData directly ===
    # =========================================================================

    def test_crop_data_pathdata(self):
        """ Test crop_data on PathData directly. """
        path = PathData(
            frame_id="robot",
            timestamps=np.array([0.5, 1.0, 1.5, 2.0, 2.5], dtype=object),
            positions=np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1],
                                   [0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU
        )
        path.crop_data(Decimal('1.0'), Decimal('2.0'))
        self.assertEqual(path.len(), 3)
        np.testing.assert_array_equal(path.timestamps.astype(float), [1.0, 1.5, 2.0])
        np.testing.assert_array_equal(path.positions.astype(float),
                                      [[1, 1, 1], [2, 2, 2], [3, 3, 3]])

    def test_crop_data_by_mask(self):
        """ Test crop_data_by_mask keeps only the rows marked True in an arbitrary mask. """
        path = PathData(
            frame_id="robot",
            timestamps=np.array([0.5, 1.0, 1.5, 2.0, 2.5], dtype=object),
            positions=np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1],
                                   [0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU
        )
        mask = np.array([True, False, True, False, True])
        path.crop_data_by_mask(mask)
        self.assertEqual(path.len(), 3)
        np.testing.assert_array_equal(path.timestamps.astype(float), [0.5, 1.5, 2.5])
        np.testing.assert_array_equal(path.positions.astype(float),
                                      [[0, 0, 0], [2, 2, 2], [4, 4, 4]])
        np.testing.assert_array_equal(path.orientations.astype(float),
                                      [[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]])

    def test_crop_data_matches_crop_data_by_mask(self):
        """ Test that crop_data's [start, end] window is equivalent to crop_data_by_mask given
        the same boolean mask, since crop_data now delegates to crop_data_by_mask. """
        timestamps = np.array([0.5, 1.0, 1.5, 2.0, 2.5], dtype=object)
        positions = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]], dtype=object)
        orientations = np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1],
                                 [0, 0, 0, 1], [0, 0, 0, 1]], dtype=object)

        path_via_window = PathData(frame_id="robot", timestamps=timestamps.copy(),
                                   positions=positions.copy(), orientations=orientations.copy(),
                                   frame=CoordinateFrame.FLU)
        path_via_mask = PathData(frame_id="robot", timestamps=timestamps.copy(),
                                 positions=positions.copy(), orientations=orientations.copy(),
                                 frame=CoordinateFrame.FLU)

        path_via_window.crop_data(Decimal('1.0'), Decimal('2.0'))
        mask = (path_via_mask.timestamps >= Decimal('1.0')) & (path_via_mask.timestamps <= Decimal('2.0'))
        path_via_mask.crop_data_by_mask(mask)

        np.testing.assert_array_equal(path_via_window.timestamps, path_via_mask.timestamps)
        np.testing.assert_array_equal(path_via_window.positions, path_via_mask.positions)
        np.testing.assert_array_equal(path_via_window.orientations, path_via_mask.orientations)

    def test_crop_to_matched_raises(self):
        """ crop_to_matched raises NotImplementedError. """
        path1 = PathData(
            frame_id="robot",
            timestamps=np.array([0.1, 0.2], dtype=object),
            positions=np.array([[0, 0, 0], [1, 1, 1]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU
        )
        path2 = PathData(
            frame_id="robot",
            timestamps=np.array([0.1, 0.2], dtype=object),
            positions=np.array([[0, 0, 0], [1, 1, 1]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU
        )
        with self.assertRaises(NotImplementedError):
            PathData.crop_to_matched(path1, path2, Decimal('0.01'))

    def test_shift_position_pathdata(self):
        """ Test shift_position on PathData directly. """
        path = PathData(
            frame_id="robot",
            timestamps=np.array([0.0, 1.0], dtype=object),
            positions=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU
        )
        path.shift_position(10.0, -20.0, 5.0)
        np.testing.assert_array_almost_equal(
            path.positions.astype(float),
            [[11.0, -18.0, 8.0], [14.0, -15.0, 11.0]])

    def test_shift_to_start_at_identity_pathdata(self):
        """ Test shift_to_start_at_identity on PathData directly. """
        path = PathData(
            frame_id="robot",
            timestamps=np.array([0.0, 1.0, 2.0], dtype=object),
            positions=np.array([[5.0, 5.0, 5.0],
                                [6.0, 5.0, 5.0],
                                [7.0, 5.0, 5.0]], dtype=object),
            orientations=np.array([[0.0, 0.0, 0.0, 1.0],
                                   [0.0, 0.0, 0.0, 1.0],
                                   [0.0, 0.0, 0.0, 1.0]], dtype=object),
            frame=CoordinateFrame.FLU
        )
        path.shift_to_start_at_identity()
        # First position should be at origin
        np.testing.assert_array_almost_equal(path.positions[0].astype(float), [0.0, 0.0, 0.0])
        # Second position should be shifted by [1, 0, 0]
        np.testing.assert_array_almost_equal(path.positions[1].astype(float), [1.0, 0.0, 0.0])

    def test_apply_transformation_pathdata(self):
        """ Test apply_transformation_left_side and right_side on PathData directly. """
        path = PathData(
            frame_id="robot",
            timestamps=np.array([0.0], dtype=object),
            positions=np.array([[1.0, 2.0, 3.0]], dtype=object),
            orientations=np.array([[-0.7071068, 0, 0, 0.7071068]], dtype=object),
            frame=CoordinateFrame.FLU
        )

        H = np.array([[0.0, -1.0,  0.0,  1.0],
                       [1.0,  0.0,  0.0,  0.0],
                       [0.0,  0.0,  1.0,  0.0],
                       [0.0,  0.0,  0.0,  1.0]])

        path.apply_transformation_left_side(H)
        np.testing.assert_array_almost_equal(
            path.positions[0].astype(float), [-1.0, 1.0, 3.0])
        np.testing.assert_array_almost_equal(
            path.orientations[0].astype(float), [0.5, 0.5, -0.5, -0.5], decimal=5)

        # Test right side
        path2 = PathData(
            frame_id="robot",
            timestamps=np.array([0.0], dtype=object),
            positions=np.array([[1.0, 2.0, 3.0]], dtype=object),
            orientations=np.array([[-0.7071068, 0, 0, 0.7071068]], dtype=object),
            frame=CoordinateFrame.FLU
        )
        path2.apply_transformation_right_side(H)
        np.testing.assert_array_almost_equal(
            path2.positions[0].astype(float), [2.0, 2.0, 3.0])
        np.testing.assert_array_almost_equal(
            path2.orientations[0].astype(float), [0.5, -0.5, -0.5, -0.5], decimal=5)

    def test_round_timestamps(self):
        """ Test that round_timestamps correctly rounds Decimal timestamps. """

        # Create a PathData object with high-precision timestamps
        path = PathData(
            frame_id="robot",
            timestamps=np.array([1.123456789, 2.987654321, 3.555555555], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0],
                                [1.0, 0.0, 0.0],
                                [2.0, 0.0, 0.0]], dtype=object),
            orientations=np.array([[0.0, 0.0, 0.0, 1.0],
                                   [0.0, 0.0, 0.0, 1.0],
                                   [0.0, 0.0, 0.0, 1.0]], dtype=object),
            frame=CoordinateFrame.FLU
        )
        original_positions = path.positions.copy()
        original_orientations = path.orientations.copy()

        # Round to 3 decimal places
        path.round_timestamps(3)

        # Verify timestamps are rounded
        self.assertEqual(path.timestamps[0], Decimal('1.123'))
        self.assertEqual(path.timestamps[1], Decimal('2.988'))
        self.assertEqual(path.timestamps[2], Decimal('3.556'))

        # Verify positions and orientations are unchanged
        np.testing.assert_array_equal(path.positions, original_positions)
        np.testing.assert_array_equal(path.orientations, original_orientations)

    def test_round_timestamps_zero_decimals(self):
        """ Test rounding to 0 decimal places. """

        path = PathData(
            frame_id="robot",
            timestamps=np.array([1.4, 2.5, 3.6], dtype=object),
            positions=np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU
        )
        path.round_timestamps(0)
        self.assertEqual(path.timestamps[0], Decimal('1'))
        self.assertEqual(path.timestamps[1], Decimal('2'))
        self.assertEqual(path.timestamps[2], Decimal('4'))

    def test_round_timestamps_invalidates_odom_cache(self):
        """ Test that round_timestamps calls _invalidate_cache, clearing OdometryData's cached poses. """

        odom = OdometryData(
            frame_id="world",
            child_frame_id="robot",
            timestamps=np.array([1.111111, 2.222222, 3.333333], dtype=object),
            positions=np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU
        )

        # Simulate cached poses
        odom.poses = ["fake_pose_1", "fake_pose_2", "fake_pose_3"]
        odom.poses_rclpy = ["fake_rclpy_1", "fake_rclpy_2"]

        # Round timestamps should clear the cache
        odom.round_timestamps(2)

        self.assertEqual(odom.poses, [])
        self.assertEqual(odom.poses_rclpy, [])
        self.assertEqual(odom.timestamps[0], Decimal('1.11'))
        self.assertEqual(odom.timestamps[1], Decimal('2.22'))
        self.assertEqual(odom.timestamps[2], Decimal('3.33'))

    def test_invalidate_cache_is_noop_on_pathdata(self):
        """ Verify _invalidate_cache is a no-op on PathData (no crash, no side effects). """
        path = PathData("r", np.array([0.0], dtype=object),
                         np.array([[0, 0, 0]], dtype=object),
                         np.array([[0, 0, 0, 1]], dtype=object),
                         CoordinateFrame.FLU)
        # Should not raise
        path._invalidate_cache()
        self.assertFalse(hasattr(path, 'poses'))

    # =========================================================================
    # ================ visualize_2D Tests (lines 353-555) =====================
    # =========================================================================

    def test_visualize_2D_mismatched_list_lengths(self):
        """ Test ValueError when input lists have different lengths. """
        path = PathData(
            frame_id="robot",
            timestamps=np.array([0.0, 1.0], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU)

        with self.assertRaises(ValueError):
            PathData.visualize_2D([path], [True, False], ['#FF0000'], ['robot'])
        with self.assertRaises(ValueError):
            PathData.visualize_2D([path], [True], ['#FF0000', '#0000FF'], ['robot'])
        with self.assertRaises(ValueError):
            PathData.visualize_2D([path], [True], ['#FF0000'], ['robot', 'robot2'])

    def test_visualize_2D_invalid_gt_color_lightness(self):
        """ Test ValueError for out-of-range gt_color_lightness_range_val. """
        path = PathData(
            frame_id="robot",
            timestamps=np.array([0.0, 1.0], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU)

        with self.assertRaises(ValueError):
            PathData.visualize_2D([path], [True], ['#FF0000'], ['robot'],
                                  gt_color_lightness_range_val=-1)
        with self.assertRaises(ValueError):
            PathData.visualize_2D([path], [True], ['#FF0000'], ['robot'],
                                  gt_color_lightness_range_val=20)

    def test_visualize_2D_save_to_file(self):
        """ Test 2D visualization saving to PDF with GT and Est paths. """
        path1 = PathData(
            frame_id="robot1",
            timestamps=np.array([0.0, 1.0, 2.0], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 0.0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU)
        path2 = PathData(
            frame_id="robot2",
            timestamps=np.array([0.0, 1.0, 2.0], dtype=object),
            positions=np.array([[0.0, 1.0, 0.0], [1.0, 2.0, 0.0], [2.0, 1.0, 0.0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU)

        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as f:
            tmp_path = f.name
        try:
            axs = PathData.visualize_2D(
                [path1, path2], [True, False], ['#FF0000', '#0000FF'],
                ['Robot1', 'Robot2'], save_path=tmp_path)
            self.assertTrue(os.path.exists(tmp_path))
            self.assertIsNotNone(axs)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_visualize_2D_no_save_path(self):
        """ Test the plt.show() code path (no save, no external axes). """
        path = PathData(
            frame_id="robot",
            timestamps=np.array([0.0, 1.0, 2.0], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 0.0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU)

        axs = PathData.visualize_2D([path], [False], ['#FF0000'], ['Robot'])
        self.assertIsNotNone(axs)

    def test_visualize_2D_external_axes_with_options(self):
        """ Test 2D vis on externally provided axes with display options. """
        path = PathData(
            frame_id="robot",
            timestamps=np.array([0.0, 1.0, 2.0], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 2.0, 0.0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU)

        fig, ax = plt.subplots()
        result = PathData.visualize_2D(
            [path], [True], ['#00FF00'], ['Robot'],
            no_background=True, show_grid=True, legend=False,
            no_border=True, disable_x_label=True, disable_y_label=True, ax=ax)
        self.assertIs(result, ax)
        plt.close(fig)

    def test_visualize_2D_background_image(self):
        """ Test 2D vis with background image, and error when x_edge missing. """
        import matplotlib.image as mpimg_saver
        img_data = np.random.randint(0, 255, (100, 150, 3), dtype=np.uint8)
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            mpimg_saver.imsave(f.name, img_data)
            tmp_img = f.name

        path = PathData(
            frame_id="robot",
            timestamps=np.array([0.0, 1.0, 2.0], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU)

        try:
            # Should succeed with x_edge provided
            fig, ax = plt.subplots()
            PathData.visualize_2D([path], [False], ['#FF0000'], ['Robot'],
                                  background_image_path=tmp_img,
                                  background_image_x_edge=10.0, ax=ax)
            plt.close(fig)

            # Should fail without x_edge
            fig2, ax2 = plt.subplots()
            with self.assertRaises(ValueError):
                PathData.visualize_2D([path], [False], ['#FF0000'], ['Robot'],
                                      background_image_path=tmp_img, ax=ax2)
            plt.close(fig2)
        finally:
            os.remove(tmp_img)

    def test_visualize_2D_label_suffixes(self):
        """ Test legend labels include GT/Est. suffixes by default, and omit them when disabled. """
        path1 = PathData(
            frame_id="robot1",
            timestamps=np.array([0.0, 1.0], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU)
        path2 = PathData(
            frame_id="robot2",
            timestamps=np.array([0.0, 1.0], dtype=object),
            positions=np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU)

        fig, ax = plt.subplots()
        PathData.visualize_2D([path1, path2], [True, False], ['#FF0000', '#0000FF'], ['R1', 'R2'], ax=ax)
        self.assertEqual([t.get_text() for t in ax.get_legend().get_texts()], ["R1 (GT)", "R2 (Est.)"])
        plt.close(fig)

        fig, ax = plt.subplots()
        PathData.visualize_2D([path1, path2], [True, False], ['#FF0000', '#0000FF'], ['R1', 'R2'], ax=ax,
                              label_suffixes=False)
        self.assertEqual([t.get_text() for t in ax.get_legend().get_texts()], ["R1", "R2"])
        plt.close(fig)

    def test_visualize_2D_exact_est_colors(self):
        """ Test exact_est_colors draws estimates in their exact color, leaving GT and the default on the lightness ramp. """
        def make_path(y: float) -> PathData:
            return PathData("robot", np.array([0.0, 1.0], dtype=object),
                            np.array([[0.0, y, 0.0], [1.0, y, 0.0]], dtype=object),
                            np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object), CoordinateFrame.FLU)

        # Estimate colors have lightness far from 9/19, so the ramp would visibly change them
        fig, ax = plt.subplots()
        PathData.visualize_2D([make_path(0.0), make_path(1.0), make_path(2.0)], [False, True, False],
                              ['#893429', '#FF0000', '#12C1CA'], ['A', 'GT', 'B'], ax=ax, exact_est_colors=True)
        expected = [(137 / 255, 52 / 255, 41 / 255), (6 / 19, 0.0, 0.0), (18 / 255, 193 / 255, 202 / 255)]
        lines = ax.get_lines()
        self.assertEqual(len(lines), 3)
        for line, y, color in zip(lines, [0.0, 1.0, 2.0], expected):
            np.testing.assert_allclose(np.asarray(line.get_ydata(), dtype=float), [y, y])
            np.testing.assert_allclose(matplotlib.colors.to_rgb(line.get_color()), color, atol=1e-9)
        plt.close(fig)

        # Default keeps estimates on the ramp at lightness 9/19
        fig, ax = plt.subplots()
        PathData.visualize_2D([make_path(0.0)], [False], ['#FF0000'], ['A'], ax=ax)
        np.testing.assert_allclose(matplotlib.colors.to_rgb(ax.get_lines()[0].get_color()), (18 / 19, 0.0, 0.0), atol=1e-9)
        plt.close(fig)

    def test_visualize_2D_yaw_rotation(self):
        """ Test yaw_rotation_deg rotates copies of all paths about their combined bounding-box center. """
        def make_path(y: float) -> PathData:
            return PathData("robot", np.array([0.0, 1.0], dtype=object),
                            np.array([[0.0, y, 0.0], [2.0, y, 0.0]], dtype=object),
                            np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object), CoordinateFrame.FLU)
        path1, path2 = make_path(0.0), make_path(2.0)

        # Box center is (1, 1), so rotating 90 deg maps (0,0)->(2,0), (2,0)->(2,2), (0,2)->(0,0), (2,2)->(0,2)
        fig, ax = plt.subplots()
        PathData.visualize_2D([path1, path2], [False, False], ['#FF0000', '#0000FF'], ['A', 'B'], ax=ax,
                              yaw_rotation_deg=90.0)
        lines = ax.get_lines()
        np.testing.assert_allclose(np.asarray(lines[0].get_xdata(), dtype=float), [2.0, 2.0], atol=1e-9)
        np.testing.assert_allclose(np.asarray(lines[0].get_ydata(), dtype=float), [0.0, 2.0], atol=1e-9)
        np.testing.assert_allclose(np.asarray(lines[1].get_xdata(), dtype=float), [0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(np.asarray(lines[1].get_ydata(), dtype=float), [0.0, 2.0], atol=1e-9)
        plt.close(fig)

        # The originals are untouched
        np.testing.assert_allclose(np.asarray(path1.positions, dtype=float), [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        np.testing.assert_allclose(np.asarray(path2.positions, dtype=float), [[0.0, 2.0, 0.0], [2.0, 2.0, 0.0]])

    def test_visualize_2D_loop_closures(self):
        """ Test loop closures draw between estimates (not GT), white without results and skip unknown robots. """
        def make_path(y: float) -> PathData:
            return PathData("robot", np.array([0.0, 1.0, 2.0], dtype=object),
                            np.array([[0.0, y, 0.0], [1.0, y, 0.0], [2.0, y, 0.0]], dtype=object),
                            np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]], dtype=object), CoordinateFrame.FLU)
        lc_data = LoopClosureData([Decimal("0.5"), Decimal("0.5")], [Decimal("1.5"), Decimal("1.5")],
                                  [("A", "B"), ("A", "C")], np.zeros((2, 3)), np.array([[0, 0, 0, 1], [0, 0, 0, 1]]))

        # GT A at y=10 comes first, so it would move the closure if it were used
        fig, ax = plt.subplots()
        with unittest.mock.patch('builtins.print') as mock_print:
            PathData.visualize_2D([make_path(10.0), make_path(0.0), make_path(5.0)], [True, False, False],
                                  ['#FF0000', '#FF0000', '#0000FF'], ['A', 'A', 'B'], ax=ax,
                                  loop_closure_data=lc_data, lc_line_width=3.0)
        mock_print.assert_called_once_with("Warning: LC robot not found in pos_cache!")

        # One closure line and its endpoint markers, then the three trajectories
        lines = ax.get_lines()
        self.assertEqual(len(lines), 5)
        for line in lines[:2]:
            np.testing.assert_allclose(np.asarray(line.get_xdata(), dtype=float), [0.5, 1.5])
            np.testing.assert_allclose(np.asarray(line.get_ydata(), dtype=float), [0.0, 5.0])
        self.assertEqual(matplotlib.colors.to_rgba(lines[0].get_color()), (1.0, 1.0, 1.0, 0.6))
        self.assertEqual(lines[0].get_linewidth(), 3.0)
        self.assertEqual(lines[1].get_marker(), 'o')
        self.assertEqual(lines[1].get_linestyle(), 'None')
        self.assertEqual(matplotlib.colors.to_rgb(lines[1].get_color()), (0.0, 0.0, 0.0))
        self.assertEqual(lines[1].get_markersize(), 3)
        self.assertEqual(len(fig.axes), 1)
        plt.close(fig)

    def test_visualize_2D_loop_closures_colored_by_error(self):
        """ Test loop closures with results are colored by translation error, clipped at lc_errors_vmax, with a colorbar. """
        def make_path(y: float) -> PathData:
            return PathData("robot", np.array([0.0, 1.0], dtype=object),
                            np.array([[0.0, y, 0.0], [1.0, y, 0.0]], dtype=object),
                            np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object), CoordinateFrame.FLU)
        lc_data = LoopClosureData([Decimal("0.0")] * 3, [Decimal("1.0")] * 3, [("A", "B")] * 3,
                                  np.zeros((3, 3)), np.array([[0, 0, 0, 1]] * 3))
        lc_data.results = LoopClosureDataResult(np.array([0.0, 2.0, 10.0]), np.zeros(3))

        # 0 m is the colormap's first color; 2 m reaches vmax and 10 m is clipped, both its last color
        fig, ax = plt.subplots()
        PathData.visualize_2D([make_path(0.0), make_path(1.0)], [False, False], ['#FF0000', '#0000FF'], ['A', 'B'],
                              ax=ax, loop_closure_data=lc_data, lc_errors_vmax=2.0)
        lc_lines = ax.get_lines()[0:6:2]
        expected = [(26 / 255, 150 / 255, 65 / 255), (215 / 255, 25 / 255, 28 / 255), (215 / 255, 25 / 255, 28 / 255)]
        for line, color in zip(lc_lines, expected):
            np.testing.assert_allclose(matplotlib.colors.to_rgb(line.get_color()), color, atol=1e-9)
        self.assertEqual(len(fig.axes), 2)
        self.assertEqual(fig.axes[1].get_ylabel(), "LC Translation Error (m)")
        plt.close(fig)

    def test_visualize_2D_google_maps_scale_bar(self):
        """ Test the scale bar's labels for each length branch, its placement at both locations, and a bad location. """
        def make_path(width: float) -> PathData:
            return PathData("robot", np.array([0.0, 1.0, 2.0], dtype=object),
                            np.array([[0.0, 0.0, 0.0], [width, 0.0, 0.0], [width, width / 4, 0.0]], dtype=object),
                            np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]], dtype=object), CoordinateFrame.FLU)

        # Width 400 pads to an x range of 440, so the bar is 110 m (a quarter) and 350 ft (106.68 m)
        for loc, y_center in [("bottom-right", 0.12), ("top-right", 0.88)]:
            fig, ax = plt.subplots()
            PathData.visualize_2D([make_path(400.0)], [False], ['#FF0000'], ['A'], ax=ax, legend=False,
                                  google_maps_scale_bar=True, google_maps_scale_bar_loc=loc)
            self.assertEqual([t.get_text() for t in ax.texts], ["110 m", "350 ft"])
            np.testing.assert_allclose(ax.texts[0].get_position(), (0.9057545462304, y_center + 0.01))
            np.testing.assert_allclose(ax.texts[1].get_position(), (0.9057545462304, y_center - 0.018))
            np.testing.assert_allclose(ax.get_lines()[1].get_xdata(), [0.68, 0.93])
            np.testing.assert_allclose(ax.get_lines()[1].get_ydata(), [y_center, y_center])
            np.testing.assert_allclose(ax.get_lines()[4].get_xdata(), [0.6875454623039998, 0.93])
            plt.close(fig)

        # Width 8000 gives a 2200 m bar, labeled to one significant figure, and 1.3 mi
        fig, ax = plt.subplots()
        PathData.visualize_2D([make_path(8000.0)], [False], ['#FF0000'], ['A'], ax=ax, google_maps_scale_bar=True)
        self.assertEqual([t.get_text() for t in ax.texts], ["2 km", "1.3 mi"])
        plt.close(fig)

        # Width 20 gives an unrounded 5.5 m bar, and feet round up to the 25 ft minimum
        fig, ax = plt.subplots()
        PathData.visualize_2D([make_path(20.0)], [False], ['#FF0000'], ['A'], ax=ax, google_maps_scale_bar=True)
        self.assertEqual([t.get_text() for t in ax.texts], ["5 m", "25 ft"])
        np.testing.assert_allclose(ax.get_lines()[1].get_xdata(), [0.68, 0.93])
        plt.close(fig)

        fig, ax = plt.subplots()
        with self.assertRaises(ValueError):
            PathData.visualize_2D([make_path(20.0)], [False], ['#FF0000'], ['A'], ax=ax, google_maps_scale_bar=True,
                                  google_maps_scale_bar_loc="top-left")
        plt.close(fig)

    def test_visualize_2D_background_image_attribution(self):
        """ Test background_image_attribution_fontsize credits Esri at that size, and no credit is drawn by default. """
        path = PathData("robot", np.array([0.0, 1.0], dtype=object),
                        np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=object),
                        np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object), CoordinateFrame.FLU)
        with tempfile.TemporaryDirectory() as tmp_dir:
            img_path = os.path.join(tmp_dir, 'bg.png')
            plt.imsave(img_path, np.zeros((10, 15, 3), dtype=np.uint8))

            fig, ax = plt.subplots()
            PathData.visualize_2D([path], [False], ['#FF0000'], ['A'], ax=ax, background_image_path=img_path,
                                  background_image_x_edge=10.0, background_image_attribution_fontsize=12)
            self.assertEqual([t.get_text() for t in ax.texts],
                             ["Source: Esri, Vantor, Earthstar Geographics, and the GIS User Community"])
            self.assertEqual(ax.texts[0].get_fontsize(), 12)
            self.assertIs(ax.texts[0].get_transform(), ax.transAxes)
            plt.close(fig)

            fig, ax = plt.subplots()
            PathData.visualize_2D([path], [False], ['#FF0000'], ['A'], ax=ax, background_image_path=img_path,
                                  background_image_x_edge=10.0)
            self.assertEqual(len(ax.texts), 0)
            plt.close(fig)

    def test_visualize_2D_only_type1_fonts(self):
        """ Test only_type1_fonts typesets every text with LaTeX through the save, restores rcParams, and needs latex. """
        path = PathData("robot", np.array([0.0, 1.0], dtype=object),
                        np.array([[0.0, 0.0, 0.0], [20.0, 5.0, 0.0]], dtype=object),
                        np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object), CoordinateFrame.FLU)
        with tempfile.TemporaryDirectory() as tmp_dir:
            for prior in (False, True):
                save_path = os.path.join(tmp_dir, f'type1_{prior}.pdf')
                with self.subTest(prior=prior), matplotlib.rc_context({"text.usetex": prior}):
                    axs = PathData.visualize_2D([path], [False], ['#FF0000'], ['A'], save_path=save_path,
                                                google_maps_scale_bar=True, only_type1_fonts=True)
                    font_types = pdf_font_types(save_path)
                    self.assertGreater(len(font_types), 0)
                    self.assertTrue(all(t == "Type1" for t in font_types), f"Non-Type-1 fonts embedded: {font_types}")
                    self.assertTrue(axs.xaxis.label.get_usetex())
                    self.assertTrue(all(t.get_usetex() for t in axs.get_legend().get_texts()))
                    self.assertTrue(all(t.get_usetex() for t in axs.texts))
                    self.assertEqual(plt.rcParams["text.usetex"], prior)

            # Without latex it fails before saving instead of embedding other fonts
            save_path = os.path.join(tmp_dir, 'no_latex.pdf')
            with unittest.mock.patch('shutil.which', return_value=None):
                with self.assertRaisesRegex(RuntimeError, "LaTeX"):
                    PathData.visualize_2D([path], [False], ['#FF0000'], ['A'], save_path=save_path,
                                          only_type1_fonts=True)
            self.assertFalse(os.path.exists(save_path))

            # The default does not use LaTeX, so keeps matplotlib's fonts
            axs = PathData.visualize_2D([path], [False], ['#FF0000'], ['A'], save_path=save_path)
            font_types = pdf_font_types(save_path)
            self.assertGreater(len(font_types), 0)
            self.assertFalse(any(t == "Type1" for t in font_types), f"Type 1 fonts embedded by default: {font_types}")
            self.assertFalse(axs.xaxis.label.get_usetex())
            self.assertFalse(any(t.get_usetex() for t in axs.get_legend().get_texts()))

    def test_visualize_2D_figsize(self):
        """ Test figsize sizes the figure visualize_2D creates. """
        path = PathData("robot", np.array([0.0, 1.0], dtype=object),
                        np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=object),
                        np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object), CoordinateFrame.FLU)
        with tempfile.TemporaryDirectory() as tmp_dir:
            axs = PathData.visualize_2D([path], [False], ['#FF0000'], ['A'], save_path=os.path.join(tmp_dir, 'a.pdf'),
                                        figsize=(9.0, 6.0))
            np.testing.assert_allclose(axs.figure.get_size_inches(), [9.0, 6.0])

    def test_visualize_2D_ylim_crop_fraction(self):
        """ Test ylim_crop_fraction trims that fraction of the y range off both the top and the bottom. """
        path = PathData("robot", np.array([0.0, 1.0, 2.0], dtype=object),
                        np.array([[0.0, 0.0, 0.0], [400.0, 0.0, 0.0], [400.0, 100.0, 0.0]], dtype=object),
                        np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]], dtype=object), CoordinateFrame.FLU)

        # The padded x range of 440 expands y to [-290/3, 590/3]; 15% of its 880/3 height is 44
        fig, ax = plt.subplots()
        PathData.visualize_2D([path], [False], ['#FF0000'], ['A'], ax=ax, ylim_crop_fraction=0.15)
        np.testing.assert_allclose(ax.get_ylim(), (-158 / 3, 458 / 3))
        np.testing.assert_allclose(ax.get_xlim(), (-20.0, 420.0))
        plt.close(fig)

        fig, ax = plt.subplots()
        PathData.visualize_2D([path], [False], ['#FF0000'], ['A'], ax=ax)
        np.testing.assert_allclose(ax.get_ylim(), (-290 / 3, 590 / 3))
        plt.close(fig)

    def test_visualize_2D_legend_patches_above(self):
        """ Test legend_patches_above draws one frameless row above the axes: estimates as patches, GT as its line. """
        def make_path(y: float) -> PathData:
            return PathData("robot", np.array([0.0, 1.0], dtype=object),
                            np.array([[0.0, y, 0.0], [1.0, y, 0.0]], dtype=object),
                            np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object), CoordinateFrame.FLU)

        fig, ax = plt.subplots()
        PathData.visualize_2D([make_path(0.0), make_path(1.0)], [True, False], ['#FF0000', '#0000FF'], ['R1', 'R2'],
                              ax=ax, exact_est_colors=True, legend_patches_above=True)
        leg = ax.get_legend()
        self.assertEqual([t.get_text() for t in leg.get_texts()], ["R1 (GT)", "R2 (Est.)"])
        self.assertEqual([t.get_fontsize() for t in leg.get_texts()], [13, 13])
        self.assertFalse(leg.get_frame_on())

        # GT keeps its dotted line in its drawn ramp color; the estimate is an edgeless patch in its exact color
        patches = leg.get_patches()
        self.assertEqual(len(patches), 1)
        np.testing.assert_allclose(patches[0].get_facecolor(), (0.0, 0.0, 1.0, 1.0), atol=1e-9)
        self.assertEqual(patches[0].get_edgecolor()[3], 0.0)
        gt_lines = leg.get_lines()
        self.assertEqual(len(gt_lines), 1)
        np.testing.assert_allclose(matplotlib.colors.to_rgb(gt_lines[0].get_color()), (6 / 19, 0.0, 0.0), atol=1e-9)
        self.assertEqual(gt_lines[0].get_linestyle(), ':')

        # One row, centered just above the axes
        fig.canvas.draw()
        leg_box, ax_box = leg.get_window_extent(), ax.get_window_extent()
        self.assertEqual(len({round(t.get_window_extent().y0, 6) for t in leg.get_texts()}), 1)
        self.assertGreaterEqual(leg_box.y0, ax_box.y1)
        self.assertLess(leg_box.y0 - ax_box.y1, 20.0)
        self.assertAlmostEqual((leg_box.x0 + leg_box.x1) / 2, (ax_box.x0 + ax_box.x1) / 2, delta=1.0)
        plt.close(fig)

    def test_visualize_2D_legend_one_entry_per_label(self):
        """ Test paths sharing a label get one legend entry, the first's, in both legend styles. """
        def make_path(y: float) -> PathData:
            return PathData("robot", np.array([0.0, 1.0], dtype=object),
                            np.array([[0.0, y, 0.0], [1.0, y, 0.0]], dtype=object),
                            np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object), CoordinateFrame.FLU)

        for legend_patches_above in (False, True):
            fig, ax = plt.subplots()
            PathData.visualize_2D([make_path(0.0), make_path(1.0), make_path(2.0)], [False, False, False],
                                  ['#FF0000', '#00FF00', '#0000FF'], ['A', 'A', 'B'], ax=ax, label_suffixes=False,
                                  exact_est_colors=True, legend_patches_above=legend_patches_above)
            leg = ax.get_legend()
            self.assertEqual([t.get_text() for t in leg.get_texts()], ["A", "B"])
            handles = leg.get_patches() if legend_patches_above else leg.get_lines()
            colors = [h.get_facecolor()[:3] if legend_patches_above else matplotlib.colors.to_rgb(h.get_color())
                      for h in handles]
            np.testing.assert_allclose(colors, [(1.0, 0.0, 0.0), (0.0, 0.0, 1.0)], atol=1e-9)
            plt.close(fig)

    def test_visualize_2D_legend_rows(self):
        """ Test legend_rows splits the legend_patches_above legend into rows filled in reading order. """
        def make_path(y: float) -> PathData:
            return PathData("robot", np.array([0.0, 1.0], dtype=object),
                            np.array([[0.0, y, 0.0], [1.0, y, 0.0]], dtype=object),
                            np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object), CoordinateFrame.FLU)

        fig, ax = plt.subplots()
        PathData.visualize_2D([make_path(0.0), make_path(1.0), make_path(2.0)], [False, False, False],
                              ['#FF0000', '#00FF00', '#0000FF'], ['A', 'B', 'C'], ax=ax, label_suffixes=False,
                              legend_patches_above=True, legend_rows=2)
        fig.canvas.draw()
        rows: dict = {}
        for text in ax.get_legend().get_texts():
            rows.setdefault(round(text.get_window_extent().y0), []).append(
                (round(text.get_window_extent().x0), text.get_text()))
        self.assertEqual([[label for _, label in sorted(rows[y])] for y in sorted(rows, reverse=True)],
                         [["A", "B"], ["C"]])
        plt.close(fig)

    # =========================================================================
    # ================ visualize_2D_video Tests ================================
    # =========================================================================

    def test_visualize_2D_video_mismatched_list_lengths(self):
        """ Test ValueError when input lists have different lengths. """
        path = PathData(
            frame_id="robot",
            timestamps=np.array([0.0, 1.0], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU)

        with self.assertRaises(ValueError):
            PathData.visualize_2D_video([path], ['#FF0000', '#0000FF'], ['robot'], video_duration_sec=1.0)
        with self.assertRaises(ValueError):
            PathData.visualize_2D_video([path], ['#FF0000'], ['robot', 'robot2'], video_duration_sec=1.0)

    def test_visualize_2D_video_save_to_file(self):
        """ Test that visualize_2D_video saves a non-empty mp4 with two robots. """
        path1 = PathData(
            frame_id="robot1",
            timestamps=np.array([0.0, 1.0, 2.0], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 0.0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU)
        path2 = PathData(
            frame_id="robot2",
            timestamps=np.array([0.5, 1.5], dtype=object),
            positions=np.array([[0.0, 1.0, 0.0], [2.0, 1.0, 0.0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU)

        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as f:
            tmp_path = f.name
        os.remove(tmp_path)
        try:
            PathData.visualize_2D_video(
                [path1, path2], ['#FF0000', '#0000FF'], ['Robot1', 'Robot2'],
                video_duration_sec=1.0, fps=4, save_path=tmp_path, title="Test Video")
            self.assertTrue(os.path.exists(tmp_path))
            self.assertGreater(os.path.getsize(tmp_path), 0)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_visualize_2D_video_background_image(self):
        """ Test visualize_2D_video with a background image, and error when x_edge missing. """
        import matplotlib.image as mpimg_saver
        img_data = np.random.randint(0, 255, (100, 150, 3), dtype=np.uint8)
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            mpimg_saver.imsave(f.name, img_data)
            tmp_img = f.name

        path = PathData(
            frame_id="robot",
            timestamps=np.array([0.0, 1.0, 2.0], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU)

        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as f:
            tmp_path = f.name
        os.remove(tmp_path)
        try:
            PathData.visualize_2D_video([path], ['#FF0000'], ['Robot'], video_duration_sec=0.5, fps=4,
                                        save_path=tmp_path, background_image_path=tmp_img,
                                        background_image_x_edge=10.0)
            self.assertTrue(os.path.exists(tmp_path))
            self.assertGreater(os.path.getsize(tmp_path), 0)

            with self.assertRaises(ValueError):
                PathData.visualize_2D_video([path], ['#FF0000'], ['Robot'], video_duration_sec=0.5,
                                            background_image_path=tmp_img)
        finally:
            os.remove(tmp_img)
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    @unittest.mock.patch('robotdataprocess.utils.VideoGenerator.cv2.VideoWriter')
    @unittest.mock.patch('robotdataprocess.utils.VideoGenerator.cv2.destroyAllWindows')
    @unittest.mock.patch('robotdataprocess.utils.VideoGenerator.cv2.waitKey', return_value=-1)
    @unittest.mock.patch('robotdataprocess.utils.VideoGenerator.cv2.imshow')
    def test_visualize_2D_video_no_save_path(self, mock_imshow, mock_waitkey, mock_destroy_all_windows, mock_video_writer):
        """ Test the live-playback code path (mocked cv2 window, no save). """
        path = PathData(
            frame_id="robot",
            timestamps=np.array([0.0, 1.0, 2.0], dtype=object),
            positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 2.0, 0.0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU)

        PathData.visualize_2D_video([path], ['#00FF00'], ['Robot'], video_duration_sec=0.5, fps=4)

        self.assertEqual(mock_imshow.call_count, 2)  # 0.5 sec * fps=4
        mock_destroy_all_windows.assert_called_once()
        mock_video_writer.assert_not_called()

    # =========================================================================
    # ======= make_start_and_end_times_match error (line 704) =================
    # =========================================================================

    def test_make_start_and_end_times_match_error_cases(self):
        """ Test ValueError for empty or mismatched-length lists. """
        path = PathData(
            frame_id="robot",
            timestamps=np.array([0.0, 1.0], dtype=object),
            positions=np.array([[0, 0, 0], [1, 0, 0]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=object),
            frame=CoordinateFrame.FLU)

        with self.assertRaises(ValueError):
            PathData.make_start_and_end_times_match([], [])
        with self.assertRaises(ValueError):
            PathData.make_start_and_end_times_match([path], [])
        with self.assertRaises(ValueError):
            PathData.make_start_and_end_times_match([], [path])
        with self.assertRaises(ValueError):
            PathData.make_start_and_end_times_match([path, path], [path])

    # =========================================================================
    # ============= seperate_PathData Tests (lines 783-800) ===================
    # =========================================================================

    def test_seperate_PathData(self):
        """ Test that seperate_PathData correctly splits a concatenated PathData. """
        path1 = PathData(
            frame_id="robot",
            timestamps=np.array([10.1, 11.1, 12.1], dtype=object),
            positions=np.array([[0.0, 4.0, 6.8], [1.0, 4.0, 6.8], [2.0, 4.0, 6.8]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 1, 0]], dtype=object),
            frame=CoordinateFrame.FLU)
        path2 = PathData(
            frame_id="robot2",
            timestamps=np.array([1.1, 2.1, 4.1], dtype=object),
            positions=np.array([[3.0, 4.0, 6.8], [4.0, 4.0, 6.8], [5.0, 4.0, 6.8]], dtype=object),
            orientations=np.array([[0, 1, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=object),
            frame=CoordinateFrame.ENU)

        concatenated = PathData.concatenate_PathData([path1, path2])
        separated = PathData.seperate_PathData([path1, path2], concatenated)

        self.assertEqual(len(separated), 2)
        self.assertEqual(separated[0].len(), 3)
        self.assertEqual(separated[1].len(), 3)
        np.testing.assert_array_equal(separated[0].positions, path1.positions)
        np.testing.assert_array_equal(separated[0].orientations, path1.orientations)
        np.testing.assert_array_equal(separated[1].positions, path2.positions)
        np.testing.assert_array_equal(separated[1].orientations, path2.orientations)

    def test_seperate_PathData_restores_timestamps(self):
        """ Test that seperate_PathData restores the original timestamps of each trajectory.
        Regression test: concatenate_PathData shifts timestamps of all but the first trajectory
        to be contiguous, and seperate_PathData must undo that shift. """
        path1 = PathData(
            frame_id="robot",
            timestamps=np.array([10.1, 11.1, 12.1], dtype=object),
            positions=np.array([[0.0, 4.0, 6.8], [1.0, 4.0, 6.8], [2.0, 4.0, 6.8]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 1, 0]], dtype=object),
            frame=CoordinateFrame.FLU)
        path2 = PathData(
            frame_id="robot2",
            timestamps=np.array([1.1, 2.1, 4.1], dtype=object),
            positions=np.array([[3.0, 4.0, 6.8], [4.0, 4.0, 6.8], [5.0, 4.0, 6.8]], dtype=object),
            orientations=np.array([[0, 1, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=object),
            frame=CoordinateFrame.ENU)

        concatenated = PathData.concatenate_PathData([path1, path2])
        separated = PathData.seperate_PathData([path1, path2], concatenated)

        # path1 timestamps should be unchanged
        np.testing.assert_array_equal(separated[0].timestamps, path1.timestamps)
        # path2 timestamps must be restored to original — NOT the shifted values from concatenation
        np.testing.assert_array_equal(separated[1].timestamps, path2.timestamps)

    def test_seperate_PathData_single_element(self):
        """ Test that seperate_PathData with a single original PathData (the self-alignment/
        non-concatenated case) returns a one-element list identical to the input, since there's
        nothing to split apart. """
        path1 = PathData(
            frame_id="robot",
            timestamps=np.array([10.1, 11.1, 12.1], dtype=object),
            positions=np.array([[0.0, 4.0, 6.8], [1.0, 4.0, 6.8], [2.0, 4.0, 6.8]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 1, 0]], dtype=object),
            frame=CoordinateFrame.FLU)

        separated = PathData.seperate_PathData([path1], path1)

        self.assertEqual(len(separated), 1)
        self.assertEqual(separated[0], path1)

    def test_seperate_PathData_paired(self):
        """ Test that seperate_PathData, given merged_PathData_paired, splits both merged
        objects in lockstep and returns a (list, paired_list) tuple. """
        path1 = PathData(
            frame_id="robot",
            timestamps=np.array([10.1, 11.1, 12.1], dtype=object),
            positions=np.array([[0.0, 4.0, 6.8], [1.0, 4.0, 6.8], [2.0, 4.0, 6.8]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 1, 0]], dtype=object),
            frame=CoordinateFrame.FLU)
        path2 = PathData(
            frame_id="robot2",
            timestamps=np.array([1.1, 2.1, 4.1], dtype=object),
            positions=np.array([[3.0, 4.0, 6.8], [4.0, 4.0, 6.8], [5.0, 4.0, 6.8]], dtype=object),
            orientations=np.array([[0, 1, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=object),
            frame=CoordinateFrame.ENU)

        concatenated = PathData.concatenate_PathData([path1, path2])
        # A second "paired" merged object, row-aligned with concatenated but otherwise arbitrary.
        concatenated_paired = deepcopy(concatenated)
        concatenated_paired.positions = concatenated_paired.positions + Decimal('100.0')

        gt_list, paired_list = PathData.seperate_PathData([path1, path2], concatenated, concatenated_paired)

        self.assertEqual(len(gt_list), 2)
        self.assertEqual(len(paired_list), 2)
        for i, original in enumerate((path1, path2)):
            self.assertEqual(gt_list[i].len(), original.len())
            self.assertEqual(paired_list[i].len(), original.len())
            np.testing.assert_array_equal(gt_list[i].timestamps, original.timestamps)
            np.testing.assert_array_equal(paired_list[i].timestamps, original.timestamps)
            np.testing.assert_array_equal(gt_list[i].positions, original.positions)
            np.testing.assert_array_equal(paired_list[i].positions, original.positions + Decimal('100.0'))

    def test_seperate_PathData_paired_length_mismatch_raises(self):
        """ Test that seperate_PathData raises if merged_PathData_paired isn't row-aligned
        (same length) with merged_PathData. """
        path1 = PathData(
            frame_id="robot",
            timestamps=np.array([10.1, 11.1, 12.1], dtype=object),
            positions=np.array([[0.0, 4.0, 6.8], [1.0, 4.0, 6.8], [2.0, 4.0, 6.8]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 1, 0]], dtype=object),
            frame=CoordinateFrame.FLU)
        mismatched_paired = PathData(
            frame_id="robot",
            timestamps=np.array([10.1, 11.1], dtype=object),
            positions=np.array([[0.0, 4.0, 6.8], [1.0, 4.0, 6.8]], dtype=object),
            orientations=np.array([[0, 0, 0, 1], [0, 0, 1, 0]], dtype=object),
            frame=CoordinateFrame.FLU)

        with self.assertRaises(ValueError):
            PathData.seperate_PathData([path1], path1, mismatched_paired)

    # =========================================================================
    # ===================== align / compute_alignment =========================
    # =========================================================================

    def _make_rotated_shifted_pair(self):
        """ Helper: est and gt paths where gt is est rotated 90 deg about z and shifted by (1, 2, 3).
        est has one extra pose (t=9.0) with no gt match within max_diff=0.1, placed far off so that
        including it would change the alignment.

        Returns:
            (gt, est): the ground truth and estimated paths.
        """
        est = PathData('robot', np.array([0.0, 1.0, 2.0, 3.0, 9.0], dtype=object),
                       np.array([[0.0, 0.0, 0.0],
                                 [1.0, 0.0, 0.0],
                                 [1.0, 2.0, 0.0],
                                 [0.0, 2.0, 1.0],
                                 [50.0, -40.0, 30.0]], dtype=object),
                       np.array([[0, 0, 0, 1]] * 5, dtype=object), CoordinateFrame.FLU)
        gt = PathData('robot', np.array([0.0, 1.0, 2.0, 3.0], dtype=object),
                      np.array([[1.0, 2.0, 3.0],
                                [1.0, 3.0, 3.0],
                                [-1.0, 3.0, 3.0],
                                [-1.0, 2.0, 4.0]], dtype=object),
                      np.array([[0, 0, 0.7071067811865476, 0.7071067811865476]] * 4, dtype=object),
                      CoordinateFrame.FLU)
        return gt, est

    def test_compute_alignment(self):
        """ The transform taking est onto gt is recovered from the matched poses only. """
        gt, est = self._make_rotated_shifted_pair()

        T = PathData.compute_alignment(gt, est, max_diff=0.1)

        np.testing.assert_allclose(T, np.array([[0.0, -1.0, 0.0, 1.0],
                                                [1.0,  0.0, 0.0, 2.0],
                                                [0.0,  0.0, 1.0, 3.0],
                                                [0.0,  0.0, 0.0, 1.0]]), atol=1e-9)

    def test_align(self):
        """ The aligned est lands on gt at the matched timestamps, and the unmatched est pose is dropped. """
        gt, est = self._make_rotated_shifted_pair()

        est_align, gt_synced = PathData.align(gt, est, max_diff=0.1)

        np.testing.assert_array_equal(est_align.timestamps.astype(float), np.array([0.0, 1.0, 2.0, 3.0]))
        np.testing.assert_array_equal(gt_synced.timestamps.astype(float), np.array([0.0, 1.0, 2.0, 3.0]))
        np.testing.assert_allclose(est_align.positions.astype(float), np.array([[1.0, 2.0, 3.0],
                                                                                [1.0, 3.0, 3.0],
                                                                                [-1.0, 3.0, 3.0],
                                                                                [-1.0, 2.0, 4.0]]), atol=1e-9)

    def test_sync_and_align_evo(self):
        """ Returns the synced gt and aligned est as evo trajectories plus the applied transform, associating by keyword. """
        from evo.core import sync
        gt, est = self._make_rotated_shifted_pair()
        real_associate = sync.associate_trajectories

        with unittest.mock.patch("robotdataprocess.data_types.PathData.sync.associate_trajectories",
                                 side_effect=real_associate) as spy:
            gt_traj, est_traj_align, T = PathData.sync_and_align_evo(gt, est, max_diff=0.1)

        self.assertEqual(spy.call_args.kwargs, {"max_diff": 0.1})
        np.testing.assert_array_equal(spy.call_args.args[0].timestamps, [0.0, 1.0, 2.0, 3.0])
        np.testing.assert_array_equal(gt_traj.timestamps, [0.0, 1.0, 2.0, 3.0])
        np.testing.assert_array_equal(est_traj_align.timestamps, [0.0, 1.0, 2.0, 3.0])
        np.testing.assert_allclose(est_traj_align.positions_xyz, gt_traj.positions_xyz, atol=1e-9)
        np.testing.assert_array_equal(T, PathData.compute_alignment(gt, est, max_diff=0.1))

    def test_calculate_traj_errors_evo_skips_round_trip(self):
        """ Metrics on the evo trajectories equal evo's own, while calculate_traj_errors delegates via to_evo. """
        from evo.core import metrics
        from evo.core.units import Unit
        gt, est = self._make_rotated_shifted_pair()
        est.positions[1] = est.positions[1] + np.array([Decimal('0.3'), Decimal('-0.2'), Decimal('0.1')], dtype=object)
        gt_traj, est_traj_align, _ = PathData.sync_and_align_evo(gt, est, max_diff=0.1)

        result = PathData.calculate_traj_errors_evo(gt_traj, est_traj_align)
        ape = metrics.APE(metrics.PoseRelation.translation_part)
        ape.process_data((deepcopy(gt_traj), deepcopy(est_traj_align)))
        self.assertEqual(result.APE.translation_part.rmse, ape.get_statistic(metrics.StatisticsType.rmse))
        self.assertGreater(result.APE.translation_part.rmse, 0.01)
        self.assertIsNone(result.APE.point_distance_error_ratio)

        # rpe_delta / rpe_delta_unit are forwarded to RPE only
        result_delta_2 = PathData.calculate_traj_errors_evo(gt_traj, est_traj_align, rpe_delta=2.0)
        rpe = metrics.RPE(metrics.PoseRelation.translation_part, delta=2.0, delta_unit=Unit.frames)
        rpe.process_data((deepcopy(gt_traj), deepcopy(est_traj_align)))
        self.assertEqual(result_delta_2.RPE.translation_part.rmse, rpe.get_statistic(metrics.StatisticsType.rmse))
        self.assertNotEqual(result_delta_2.RPE.translation_part.rmse, result.RPE.translation_part.rmse)
        self.assertEqual(result_delta_2.APE.translation_part.rmse, result.APE.translation_part.rmse)

        # calculate_traj_errors is the same computation on the PathData's to_evo() trajectories
        est_align, gt_synced = PathData.align(gt, est, max_diff=0.1)
        self.assertEqual(PathData.calculate_traj_errors(gt_synced, est_align, rpe_delta=2.0).to_dict(),
                         PathData.calculate_traj_errors_evo(gt_synced.to_evo(), est_align.to_evo(),
                                                            rpe_delta=2.0).to_dict())

    # =========================================================================
    # === Regression: independent per-side seperate_PathData desyncs poses ====
    # =========================================================================

    def _make_boundary_mismatch_aligned_trajectories(self):
        """ Helper: builds a 2-robot gt/est scenario where align()'s internal
        associate_trajectories (evo's sync.associate_trajectories) genuinely produces a
        duplicated timestamp near a robot boundary -- one side's associated trajectory ends
        up with 3 rows very close to the boundary (2 of them duplicate values), the other
        side with 3 distinct rows, only one of which coincides with the duplicate value. Splitting each side independently by its own [start, end] window (the old
        seperate_PathData behavior) then keeps a different number of those rows on each
        side of the boundary, desyncing the per-robot pose counts.

        Returns:
            (gt_lst, est_lst, gt_synced, est_align): the post-match per-robot lists (used as
            seperate_PathData's boundary source) and the merged, associated/aligned pair.
        """
        def mk(ts):
            n = len(ts)
            positions = np.array([[float(i), float(i % 3), float((i * 7) % 5)] for i in range(n)], dtype=object)
            orientations = np.array([[0, 0, 0, 1]] * n, dtype=object)
            return PathData('robot', np.array(ts, dtype=object), positions, orientations, CoordinateFrame.FLU)

        # Robot A: gt has two points (1.99, 2.06) straddling the robot-boundary (2.05) that
        # both fall within max_diff=0.1 of est's single nearby point (2.05, also the shared
        # boundary value) and of no other est point -- so both nearest-match to it.
        gtA = mk([0.0, 1.0, 1.99, 2.06, 2.05])
        estA = mk([0.0, 1.0, 2.05])
        # Robot B: filler, chosen so gt has fewer points overall than est (est ends up the
        # "longer" trajectory in evo's sync.associate_trajectories, which is where duplicate
        # timestamps can appear).
        gtB = mk([10.0, 11.0])
        estB = mk([10.0, 11.0, 11.5, 12.0, 12.5, 13.0])

        est_lst, gt_lst = PathData.make_start_and_end_times_match([estA, estB], [gtA, gtB])
        gt_merged = PathData.concatenate_PathData(gt_lst)
        est_merged = PathData.concatenate_PathData(est_lst)
        est_align, gt_synced = PathData.align(gt_merged, est_merged, max_diff=0.1)
        return gt_lst, est_lst, gt_synced, est_align

    def test_independent_seperate_PathData_calls_desync_pose_counts(self):
        """ Regression test for the original bug: splitting an align()-produced gt/est pair
        via two independent seperate_PathData calls (one per side) can select a different
        number of rows for the same robot, which calculate_traj_errors then rejects. """
        from evo.core.metrics import MetricsException

        gt_lst, est_lst, gt_synced, est_align = self._make_boundary_mismatch_aligned_trajectories()

        gt_list = PathData.seperate_PathData(gt_lst, gt_synced)
        est_list = PathData.seperate_PathData(est_lst, est_align)

        # The desync is already visible in the per-robot pose counts...
        self.assertNotEqual(gt_list[0].len(), est_list[0].len())
        # ...and calculate_traj_errors refuses to compute errors between mismatched trajectories.
        with self.assertRaises(MetricsException):
            PathData.calculate_traj_errors(gt_list[0], est_list[0])

    def test_paired_seperate_PathData_keeps_pose_counts_in_sync(self):
        """ Same scenario as test_independent_seperate_PathData_calls_desync_pose_counts, but
        using seperate_PathData's paired form (one shared row mask for both sides) -- the
        per-robot pose counts stay in sync and calculate_traj_errors succeeds. """
        gt_lst, est_lst, gt_synced, est_align = self._make_boundary_mismatch_aligned_trajectories()

        gt_list, est_list = PathData.seperate_PathData(gt_lst, gt_synced, est_align)

        self.assertEqual(gt_list[0].len(), est_list[0].len())
        result = PathData.calculate_traj_errors(gt_list[0], est_list[0])
        self.assertIsNotNone(result.APE)

    # =========================================================================
    # =================== to_txt_file / to_tum Tests ==========================
    # =========================================================================

    def _make_path(self):
        """ Helper: a small PathData with known values for txt/tum tests. """
        return PathData(
            frame_id="world",
            timestamps=np.array([1.0, 2.0, 3.0], dtype=object),
            positions=np.array([[1.1, 2.2, 3.3],
                                [4.4, 5.5, 6.6],
                                [7.7, 8.8, 9.9]], dtype=object),
            orientations=np.array([[0.1, 0.2, 0.3, 0.9],
                                   [0.0, 0.0, 0.0, 1.0],
                                   [0.5, 0.5, 0.5, 0.5]], dtype=object),
            frame=CoordinateFrame.FLU
        )

    def test_to_txt_file_default_round_trip(self):
        """
        Writing with default data_to_column and reading back with default
        column_to_data (from_txt) should reproduce the original data.
        """
        path = self._make_path()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out.txt"
            path.to_txt_file(out)

            # Verify column order: ts x y z qw qx qy qz
            first_row = open(out).readline().split()
            self.assertEqual(len(first_row), 8)
            self.assertAlmostEqual(float(first_row[0]), 1.0)   # timestamp
            self.assertAlmostEqual(float(first_row[1]), 1.1)   # x
            self.assertAlmostEqual(float(first_row[4]), 0.9)   # qw at index 4

            loaded = PathData.from_txt(out, "world", CoordinateFrame.FLU, header_included=False)
            np.testing.assert_array_almost_equal(
                loaded.timestamps.astype(float), path.timestamps.astype(float), decimal=9)
            np.testing.assert_array_almost_equal(
                loaded.positions.astype(float), path.positions.astype(float), decimal=9)
            np.testing.assert_array_almost_equal(
                loaded.orientations.astype(float), path.orientations.astype(float), decimal=9)

    def test_to_txt_file_custom_data_to_column(self):
        """
        A custom data_to_column permutation should place fields in the specified
        columns and be recoverable via the inverse column_to_data.
        """
        path = self._make_path()
        # Swap qw (index 4) and timestamp (index 0): data_to_column[0]=4, [4]=0
        # Full permutation: ts→4, x→1, y→2, z→3, qw→0, qx→5, qy→6, qz→7
        data_to_column = [4, 1, 2, 3, 0, 5, 6, 7]
        # Inverse (column_to_data): col0=qw(4), col1=x(1), col2=y(2), col3=z(3),
        #                            col4=ts(0), col5=qx(5), col6=qy(6), col7=qz(7)
        column_to_data = [4, 1, 2, 3, 0, 5, 6, 7]  # same as data_to_column here

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "custom.txt"
            path.to_txt_file(out, data_to_column=data_to_column)

            # Column 0 should now hold qw of first row
            first_row = open(out).readline().split()
            self.assertAlmostEqual(float(first_row[0]), 0.9)   # qw
            self.assertAlmostEqual(float(first_row[4]), 1.0)   # timestamp

            loaded = PathData.from_txt(out, "world", CoordinateFrame.FLU,
                                            header_included=False,
                                            column_to_data=column_to_data)
            np.testing.assert_array_almost_equal(
                loaded.timestamps.astype(float), path.timestamps.astype(float), decimal=9)
            np.testing.assert_array_almost_equal(
                loaded.positions.astype(float), path.positions.astype(float), decimal=9)
            np.testing.assert_array_almost_equal(
                loaded.orientations.astype(float), path.orientations.astype(float), decimal=9)

    def test_to_txt_file_existing_file_raises(self):
        """ to_txt_file should raise ValueError when the output file already exists. """
        path = self._make_path()
        with tempfile.TemporaryDirectory() as tmp_dir:
            existing = Path(tmp_dir) / 'existing.txt'
            existing.write_text('original contents\n')
            with self.assertRaises(ValueError):
                path.to_txt_file(existing)
            self.assertEqual(existing.read_text(), 'original contents\n')

    def test_to_tum_format_and_round_trip(self):
        """
        to_tum() should write TUM format (ts x y z qx qy qz qw) and be
        recoverable via from_txt with column_to_data=[0,1,2,3,7,4,5,6].
        """
        path = self._make_path()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "tum.txt"
            path.to_tum(out)

            # Verify column order: ts x y z qx qy qz qw
            first_row = open(out).readline().split()
            self.assertEqual(len(first_row), 8)
            self.assertAlmostEqual(float(first_row[0]), 1.0)   # timestamp
            self.assertAlmostEqual(float(first_row[1]), 1.1)   # x
            self.assertAlmostEqual(float(first_row[4]), 0.1)   # qx at index 4
            self.assertAlmostEqual(float(first_row[7]), 0.9)   # qw at index 7

            # Round-trip via from_txt with TUM column_to_data
            loaded = PathData.from_txt(out, "world", CoordinateFrame.FLU,
                                            header_included=False,
                                            column_to_data=[0, 1, 2, 3, 7, 4, 5, 6])
            np.testing.assert_array_almost_equal(
                loaded.timestamps.astype(float), path.timestamps.astype(float), decimal=9)
            np.testing.assert_array_almost_equal(
                loaded.positions.astype(float), path.positions.astype(float), decimal=9)
            np.testing.assert_array_almost_equal(
                loaded.orientations.astype(float), path.orientations.astype(float), decimal=9)

    def test_to_tum_existing_file_raises(self):
        """ to_tum() should raise ValueError when the output file already exists. """
        path = self._make_path()
        with tempfile.TemporaryDirectory() as tmp_dir:
            existing = Path(tmp_dir) / 'existing.tum'
            existing.write_text('original contents\n')
            with self.assertRaises(ValueError):
                path.to_tum(existing)
            self.assertEqual(existing.read_text(), 'original contents\n')

    def test_from_tum_round_trip(self):
        """
        Writing with to_tum() and reading back with from_tum() should reproduce
        the original data exactly.
        """
        path = self._make_path()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "tum.txt"
            path.to_tum(out)

            loaded = PathData.from_tum(out, "world", CoordinateFrame.FLU)
            np.testing.assert_array_almost_equal(
                loaded.timestamps.astype(float), path.timestamps.astype(float), decimal=9)
            np.testing.assert_array_almost_equal(
                loaded.positions.astype(float), path.positions.astype(float), decimal=9)
            np.testing.assert_array_almost_equal(
                loaded.orientations.astype(float), path.orientations.astype(float), decimal=9)
            self.assertEqual(loaded.frame_id, "world")
            self.assertEqual(loaded.frame, CoordinateFrame.FLU)

    def test_from_tum_reads_column_order(self):
        """
        from_tum() must interpret qw as the last (8th) column, not the 5th.
        Use a hand-crafted file where qw != qx to confirm the mapping is correct.
        """
        with tempfile.TemporaryDirectory() as d:
            tum_file = Path(d) / "manual.txt"
            # Row: ts=5.0  x=1  y=2  z=3  qx=0.1  qy=0.2  qz=0.3  qw=0.9
            tum_file.write_text("5.0 1.0 2.0 3.0 0.1 0.2 0.3 0.9\n")

            loaded = PathData.from_tum(tum_file, "map", CoordinateFrame.FLU)
            self.assertEqual(loaded.len(), 1)
            self.assertAlmostEqual(float(loaded.timestamps[0]), 5.0)
            np.testing.assert_array_almost_equal(
                loaded.positions[0].astype(float), [1.0, 2.0, 3.0])
            # orientations stored as (qx, qy, qz, qw)
            np.testing.assert_array_almost_equal(
                loaded.orientations[0].astype(float), [0.1, 0.2, 0.3, 0.9])

    def test_from_tum_multiple_rows(self):
        """ from_tum() loads all rows and assigns the correct frame_id and frame. """
        with tempfile.TemporaryDirectory() as d:
            tum_file = Path(d) / "multi.txt"
            tum_file.write_text(
                "1.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
                "2.0 1.0 2.0 3.0 0.5 0.5 0.5 0.5\n"
                "3.0 4.0 5.0 6.0 0.0 0.0 1.0 0.0\n"
            )

            loaded = PathData.from_tum(tum_file, "odom", CoordinateFrame.NED)
            self.assertEqual(loaded.len(), 3)
            self.assertEqual(loaded.frame_id, "odom")
            self.assertEqual(loaded.frame, CoordinateFrame.NED)
            np.testing.assert_array_almost_equal(
                loaded.timestamps.astype(float), [1.0, 2.0, 3.0])
            np.testing.assert_array_almost_equal(
                loaded.positions[1].astype(float), [1.0, 2.0, 3.0])
            # Second row: qx=0.5, qy=0.5, qz=0.5, qw=0.5
            np.testing.assert_array_almost_equal(
                loaded.orientations[1].astype(float), [0.5, 0.5, 0.5, 0.5])
            # Third row: qx=0.0, qy=0.0, qz=1.0, qw=0.0
            np.testing.assert_array_almost_equal(
                loaded.orientations[2].astype(float), [0.0, 0.0, 1.0, 0.0])

    def test_from_tum_odometrydata(self):
        """
        OdometryData.from_tum() should return an OdometryData with the correct
        child_frame_id set and correctly parsed TUM column order.
        """
        from robotdataprocess.data_types.OdometryData import OdometryData
        with tempfile.TemporaryDirectory() as d:
            tum_file = Path(d) / "odom.txt"
            tum_file.write_text("10.0 1.0 2.0 3.0 0.0 0.0 0.0 1.0\n")

            loaded = OdometryData.from_tum(tum_file, "world", "robot", CoordinateFrame.FLU)
            self.assertIsInstance(loaded, OdometryData)
            self.assertEqual(loaded.child_frame_id, "robot")
            np.testing.assert_array_almost_equal(
                loaded.positions[0].astype(float), [1.0, 2.0, 3.0])
            np.testing.assert_array_almost_equal(
                loaded.orientations[0].astype(float), [0.0, 0.0, 0.0, 1.0])

    def test_to_txt_file_odometrydata_inherits(self):
        """ OdometryData should inherit to_txt_file and to_tum from PathData. """
        from robotdataprocess.data_types.OdometryData import OdometryData
        odom = OdometryData(
            frame_id="world", child_frame_id="robot",
            timestamps=np.array([10.0, 11.0], dtype=object),
            positions=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=object),
            orientations=np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=object),
            frame=CoordinateFrame.FLU
        )
        with tempfile.TemporaryDirectory() as d:
            txt_out = Path(d) / "odom.txt"
            tum_out = Path(d) / "odom_tum.txt"
            odom.to_txt_file(txt_out)
            odom.to_tum(tum_out)
            self.assertTrue(txt_out.exists())
            self.assertTrue(tum_out.exists())
            # Verify TUM qw is last for OdometryData as well
            first_row = open(tum_out).readline().split()
            self.assertAlmostEqual(float(first_row[7]), 1.0)   # qw


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestPathDataFromG2O(unittest.TestCase):

    G2O_PATH = Path(__file__).parent / "files" / "test_PathData" / "test_g2o" / "result.g2o"
    TIME_PATH = Path(__file__).parent / "files" / "test_PathData" / "test_g2o" / "odom_all.time.txt"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_minimal_g2o(self, lines):
        """Write a list of strings to a temp g2o file, return its path."""
        import tempfile
        f = tempfile.NamedTemporaryFile(mode='w', suffix='.g2o', delete=False)
        f.write('\n'.join(lines) + '\n')
        f.flush()
        return Path(f.name)

    def _make_minimal_time(self, entries):
        """Write (robot_id, kf_id, ts_ns) tuples to a temp time file."""
        import tempfile
        f = tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False)
        for robot_id, kf_id, ts_ns in entries:
            f.write(f"{robot_id} {kf_id} {ts_ns} xxx\n")
        f.flush()
        return Path(f.name)

    def _key(self, char, idx):
        return (ord(char) << 56) | idx

    # ------------------------------------------------------------------
    # Count / shape
    # ------------------------------------------------------------------

    def test_robot_a_count(self):
        result = PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'a', 'world', CoordinateFrame.FLU)
        self.assertEqual(len(result.timestamps), 2297)

    def test_robot_b_count(self):
        result = PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'b', 'world', CoordinateFrame.FLU)
        self.assertEqual(len(result.timestamps), 2346)

    def test_positions_shape(self):
        result = PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'a', 'world', CoordinateFrame.FLU)
        self.assertEqual(result.positions.shape, (2297, 3))

    def test_orientations_shape(self):
        result = PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'a', 'world', CoordinateFrame.FLU)
        self.assertEqual(result.orientations.shape, (2297, 4))

    # ------------------------------------------------------------------
    # First-entry values (robot 'a', idx=0)
    # ------------------------------------------------------------------

    def test_first_position_robot_a(self):
        result = PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'a', 'world', CoordinateFrame.FLU)
        np.testing.assert_allclose(
            result.positions[0].astype(float),
            [-0.00309295, -7.58408e-05, -0.849994],
            rtol=1e-5,
        )

    def test_first_orientation_robot_a(self):
        result = PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'a', 'world', CoordinateFrame.FLU)
        np.testing.assert_allclose(
            result.orientations[0].astype(float),
            [-4.46122e-05, 0.00181938, 8.1167e-08, 0.999998],
            rtol=1e-5,
        )

    def test_first_position_robot_b(self):
        result = PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'b', 'world', CoordinateFrame.FLU)
        np.testing.assert_allclose(
            result.positions[0].astype(float),
            [-20.1833, 153.133, -0.89806],
            rtol=1e-4,
        )

    def test_first_orientation_robot_b(self):
        result = PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'b', 'world', CoordinateFrame.FLU)
        np.testing.assert_allclose(
            result.orientations[0].astype(float),
            [0.0149417, -0.00782986, -0.70758, 0.706432],
            rtol=1e-5,
        )

    # ------------------------------------------------------------------
    # Timestamps
    # ------------------------------------------------------------------

    def test_first_timestamp_robot_a(self):
        result = PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'a', 'world', CoordinateFrame.FLU)
        self.assertEqual(result.timestamps[0], Decimal('0.05'))

    def test_first_timestamp_robot_b(self):
        result = PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'b', 'world', CoordinateFrame.FLU)
        self.assertEqual(result.timestamps[0], Decimal('0.05'))

    def test_mid_timestamp_robot_a(self):
        result = PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'a', 'world', CoordinateFrame.FLU)
        self.assertEqual(result.timestamps[500], Decimal('83.4'))
        self.assertEqual(result.timestamps[1500], Decimal('250.05'))

    def test_last_timestamp_robot_b(self):
        result = PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'b', 'world', CoordinateFrame.FLU)
        self.assertEqual(result.timestamps[500], Decimal('83.4'))
        self.assertEqual(result.timestamps[2345], Decimal('390.9'))

    def test_timestamps_are_sorted(self):
        result = PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'a', 'world', CoordinateFrame.FLU)
        ts = result.timestamps.astype(float)
        self.assertTrue(np.all(ts[1:] >= ts[:-1]))

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def test_frame_id_assigned(self):
        result = PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'a', 'odom', CoordinateFrame.FLU)
        self.assertEqual(result.frame_id, 'odom')

    def test_coordinate_frame_assigned(self):
        result = PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'a', 'world', CoordinateFrame.NED)
        self.assertEqual(result.frame, CoordinateFrame.NED)

    def test_returns_pathdata_instance(self):
        result = PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'a', 'world', CoordinateFrame.FLU)
        self.assertIsInstance(result, PathData)

    # ------------------------------------------------------------------
    # Sorted by keyframe index (out-of-order g2o)
    # ------------------------------------------------------------------

    def test_sorted_by_keyframe_index(self):
        # Write vertices in reverse index order; result should still be idx-ascending.
        key0 = self._key('a', 0)
        key1 = self._key('a', 1)
        key2 = self._key('a', 2)
        g2o = self._make_minimal_g2o([
            f"VERTEX_SE3:QUAT {key2} 3.0 0.0 0.0 0.0 0.0 0.0 1.0",
            f"VERTEX_SE3:QUAT {key0} 1.0 0.0 0.0 0.0 0.0 0.0 1.0",
            f"VERTEX_SE3:QUAT {key1} 2.0 0.0 0.0 0.0 0.0 0.0 1.0",
        ])
        time = self._make_minimal_time([
            (0, 0, 1_000_000_000),
            (0, 1, 2_000_000_000),
            (0, 2, 3_000_000_000),
        ])
        result = PathData.from_g2o(g2o, time, 'a', 'world', CoordinateFrame.FLU)
        x_vals = result.positions[:, 0].astype(float)
        np.testing.assert_array_equal(x_vals, [1.0, 2.0, 3.0])

    # ------------------------------------------------------------------
    # names_override
    # ------------------------------------------------------------------

    def test_names_override_maps_char_to_name(self):
        key0 = self._key('a', 0)
        key1 = self._key('b', 0)
        g2o = self._make_minimal_g2o([
            f"VERTEX_SE3:QUAT {key0} 1.0 0.0 0.0 0.0 0.0 0.0 1.0",
            f"VERTEX_SE3:QUAT {key1} 2.0 0.0 0.0 0.0 0.0 0.0 1.0",
        ])
        time = self._make_minimal_time([
            (0, 0, 1_000_000_000),
            (1, 0, 2_000_000_000),
        ])
        override = {'a': 'aerial-07', 'b': 'ground-03'}
        result = PathData.from_g2o(g2o, time, 'ground-03', 'world', CoordinateFrame.FLU, names_override=override)
        self.assertEqual(len(result.timestamps), 1)
        self.assertAlmostEqual(float(result.positions[0][0]), 2.0)

    def test_names_override_none_uses_char_directly(self):
        key0 = self._key('a', 0)
        g2o = self._make_minimal_g2o([
            f"VERTEX_SE3:QUAT {key0} 5.0 0.0 0.0 0.0 0.0 0.0 1.0",
        ])
        time = self._make_minimal_time([(0, 0, 500_000_000)])
        result = PathData.from_g2o(g2o, time, 'a', 'world', CoordinateFrame.FLU, names_override=None)
        self.assertEqual(len(result.timestamps), 1)

    def test_names_override_char_not_in_dict_kept_as_is(self):
        # 'b' not in override dict — should still match robot='b'
        key0 = self._key('a', 0)
        key1 = self._key('b', 0)
        g2o = self._make_minimal_g2o([
            f"VERTEX_SE3:QUAT {key0} 1.0 0.0 0.0 0.0 0.0 0.0 1.0",
            f"VERTEX_SE3:QUAT {key1} 2.0 0.0 0.0 0.0 0.0 0.0 1.0",
        ])
        time = self._make_minimal_time([
            (0, 0, 1_000_000_000),
            (1, 0, 2_000_000_000),
        ])
        result = PathData.from_g2o(g2o, time, 'b', 'world', CoordinateFrame.FLU, names_override={'a': 'aerial'})
        self.assertEqual(len(result.timestamps), 1)
        self.assertAlmostEqual(float(result.positions[0][0]), 2.0)

    # ------------------------------------------------------------------
    # Non-vertex lines ignored
    # ------------------------------------------------------------------

    def test_edge_lines_skipped(self):
        key0 = self._key('a', 0)
        key1 = self._key('a', 1)
        # EDGE line uses same key format but must be ignored
        edge_key = self._key('a', 99)
        g2o = self._make_minimal_g2o([
            f"VERTEX_SE3:QUAT {key0} 1.0 0.0 0.0 0.0 0.0 0.0 1.0",
            f"EDGE_SE3:QUAT {edge_key} {edge_key} 0.0 0.0 0.0 0.0 0.0 0.0 1.0 1 0 0 0 0 0 1 0 0 0 0 1 0 0 0 1 0 0 1 0 1",
            f"VERTEX_SE3:QUAT {key1} 2.0 0.0 0.0 0.0 0.0 0.0 1.0",
        ])
        time = self._make_minimal_time([
            (0, 0, 1_000_000_000),
            (0, 1, 2_000_000_000),
        ])
        result = PathData.from_g2o(g2o, time, 'a', 'world', CoordinateFrame.FLU)
        self.assertEqual(len(result.timestamps), 2)

    def test_comment_lines_skipped(self):
        key0 = self._key('a', 0)
        g2o = self._make_minimal_g2o([
            "# This is a comment",
            f"VERTEX_SE3:QUAT {key0} 1.0 0.0 0.0 0.0 0.0 0.0 1.0",
        ])
        time = self._make_minimal_time([(0, 0, 1_000_000_000)])
        result = PathData.from_g2o(g2o, time, 'a', 'world', CoordinateFrame.FLU)
        self.assertEqual(len(result.timestamps), 1)

    def test_blank_lines_skipped(self):
        key0 = self._key('a', 0)
        g2o = self._make_minimal_g2o([
            "",
            f"VERTEX_SE3:QUAT {key0} 1.0 0.0 0.0 0.0 0.0 0.0 1.0",
            "",
        ])
        time = self._make_minimal_time([(0, 0, 1_000_000_000)])
        result = PathData.from_g2o(g2o, time, 'a', 'world', CoordinateFrame.FLU)
        self.assertEqual(len(result.timestamps), 1)

    # ------------------------------------------------------------------
    # Error: unknown robot
    # ------------------------------------------------------------------

    def test_raises_for_unknown_robot(self):
        with self.assertRaises(ValueError):
            PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'z', 'world', CoordinateFrame.FLU)

    def test_raises_error_message_contains_robot_name(self):
        with self.assertRaises(ValueError, msg="error message should mention the robot name"):
            try:
                PathData.from_g2o(self.G2O_PATH, self.TIME_PATH, 'z', 'world', CoordinateFrame.FLU)
            except ValueError as e:
                self.assertIn('z', str(e))
                raise

    def test_raises_for_unknown_robot_with_names_override(self):
        with self.assertRaises(ValueError):
            PathData.from_g2o(
                self.G2O_PATH, self.TIME_PATH, 'no-such-robot', 'world', CoordinateFrame.FLU,
                names_override={'a': 'aerial', 'b': 'ground'},
            )


if __name__ == "__main__":
    unittest.main()