import getpass
import matplotlib.pyplot as plt
import sys
from pathlib import Path
from robotdataprocess.data_types.OdometryData import OdometryData, CoordinateFrame
from robotdataprocess.data_types.PathData import PathData
from robotdataprocess.utils.conversion_utils import dec_arr_to_float_arr
from robotdataprocess.utils.visualization_utils import add_satellite_attribution, download_satellite_image
import tempfile
from typing import Tuple

sys.path.insert(0, str(Path('/home') / getpass.getuser() / 'Research' / 'ROMAN_DEVEL'))
sys.path.insert(0, str(Path(__file__).parent))
from MeronomyGraph.data_loading.constellation import ConstellationDataLoaderSLAM
from results_ROMAN import gnss_to_gt_data_ROMAN, load_gnss_ROMAN

def load_odom(dataset_path: str, robot_name: str) -> Tuple[OdometryData, OdometryData]:
    """
    Loads a robot's onboard odometry, as MeronomyGraph's Constellation dataloader reads it (z-up, cropped to the GNSS
    track), moved from the odometry child frame to the GPS antenna. Also returns the odometry as recorded in the bag
    (no z-up correction or antenna offset), cropped to the same span.

    Args:
        dataset_path (str): Root directory for one dataset version, e.g. ".../Constellation_Dataset/V1.2".
        robot_name (str): Robot name, e.g. "Go2".
    Returns:
        Tuple[OdometryData, OdometryData]: ``(recorded_data, est_data)``.
    """
    _, _, _, est_data = ConstellationDataLoaderSLAM.load_sensor_streams(dataset_path, robot_name, False, False,
                                                                        skip_images=True)
    calibration = ConstellationDataLoaderSLAM.get_calibration(dataset_path, robot_name)
    est_data.apply_transformation_right_side(calibration.T_O_to_OPT @ calibration.T_OPT_to_GTF)

    recorded_data = OdometryData.from_ros2_bag(Path(dataset_path) / 'data' / robot_name, '/' + robot_name + '/odom',
                                               CoordinateFrame.FLU)
    recorded_data.crop_data(est_data.timestamps[0], est_data.timestamps[-1])
    return recorded_data, est_data

def main():
    robot_names = ["Go2", "Thunderstrike"]
    dataset_version = "V1.3"
    dataset_path = str(Path('/media') / getpass.getuser() / 'T73' / 'Constellation_Dataset' / dataset_version)
    gnss_list, origin = load_gnss_ROMAN(dataset_version, robot_names)
    gt_data_list = gnss_to_gt_data_ROMAN(gnss_list, origin)

    for robot_name, gnss, gt_data in zip(robot_names, gnss_list, gt_data_list):
        print("\n=== Processing results for robot:", robot_name)
        recorded_data, est_data = load_odom(dataset_path, robot_name)
        recorded_data.visualize_3D([], [robot_name + ' Odometry (Recorded)'])
        est_data.visualize_3D([], [robot_name + ' Odometry (Unaligned)'])

        # GNSS has no orientation, so only ATE is meaningful (rotation errors and RTE need GT orientations)
        metrics_dictionary, est_aligned, gt_synced = OdometryData.align_and_calculate_traj_errors(
            gt_data, est_data, max_diff=0.1, visualize=True)
        print("Robot: ", robot_name, "RMS ATE: ", metrics_dictionary.APE.translation_part.rmse)

        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = Path(tmp_dir) / 'satellite.png'
            x_edge_m, center_m = download_satellite_image(dec_arr_to_float_arr(gnss.lat_lon_alt[:, :2]), origin[:2],
                                                          20.0, image_path)
            _, ax = plt.subplots()
            PathData.visualize_2D([gt_synced, est_aligned], [True, False], ['#1f77b4', '#ff7f0e'],
                                  [robot_name + ' GPS', robot_name + ' Odometry (Aligned)'], line_width=2.0,
                                  background_image_path=str(image_path), background_image_x_edge=x_edge_m,
                                  background_image_extent_offsets=center_m, ax=ax, label_suffixes=False,
                                  exact_est_colors=True)
            add_satellite_attribution(ax, 6)
            plt.show()

if __name__ == "__main__":
    main()
