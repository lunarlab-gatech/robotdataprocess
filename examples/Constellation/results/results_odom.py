import getpass
import matplotlib.pyplot as plt
import sys
from pathlib import Path
from robotdataprocess.data_types.GNSSData import GNSSData
from robotdataprocess.data_types.OdometryData import OdometryData, CoordinateFrame
from robotdataprocess.data_types.PathData import PathData
from robotdataprocess.utils.conversion_utils import dec_arr_to_float_arr
from robotdataprocess.utils.visualization_utils import download_satellite_image
import tempfile
from typing import Tuple

sys.path.insert(0, str(Path('/home') / getpass.getuser() / 'Research' / 'ROMAN_DEVEL'))
from MeronomyGraph.data_loading.constellation import ConstellationDataLoaderSLAM

def load_odom_and_gt(dataset_path: str, robot_name: str) -> Tuple[OdometryData, OdometryData, OdometryData, GNSSData]:
    """
    Loads a robot's onboard odometry, as MeronomyGraph's Constellation dataloader reads it (z-up, cropped to the GNSS
    track), moved from the odometry child frame to the GPS antenna, along with its GNSS ground truth in the
    dataloader's shared ENU frame. Also returns the odometry as recorded in the bag (no z-up correction or antenna
    offset), cropped to the same span, and the raw GNSS track.

    Args:
        dataset_path (str): Root directory for one dataset version, e.g. ".../Constellation_Dataset/V1.2".
        robot_name (str): Robot name, e.g. "Go2".
    Returns:
        Tuple[OdometryData, OdometryData, OdometryData, GNSSData]: ``(recorded_data, est_data, gt_data, gnss)``.
    """
    _, _, _, est_data = ConstellationDataLoaderSLAM.load_sensor_streams(dataset_path, robot_name, False, False,
                                                                        skip_images=True)
    calibration = ConstellationDataLoaderSLAM.get_calibration(dataset_path, robot_name)
    est_data.apply_transformation_right_side(calibration.T_O_to_OPT @ calibration.T_OPT_to_GTF)

    recorded_data = OdometryData.from_ros2_bag(Path(dataset_path) / 'data' / robot_name, '/' + robot_name + '/odom',
                                               CoordinateFrame.FLU)
    recorded_data.crop_data(est_data.timestamps[0], est_data.timestamps[-1])

    gnss = ConstellationDataLoaderSLAM._load_gnss(dataset_path, robot_name)
    gt_path = gnss.to_PathData('enu', ConstellationDataLoaderSLAM._enu_origin(dataset_path))
    gt_data = gt_path.to_OdometryData('enu', robot_name + '/gps')
    return recorded_data, est_data, gt_data, gnss

def main():
    robot_names = ["Go2", "Thunderstrike"]
    dataset_version = "V1.3"
    dataset_path = str(Path('/media') / getpass.getuser() / 'T73' / 'Constellation_Dataset' / dataset_version)
    origin = ConstellationDataLoaderSLAM._enu_origin(dataset_path)

    for robot_name in robot_names:
        print("\n=== Processing results for robot:", robot_name)
        recorded_data, est_data, gt_data, gnss = load_odom_and_gt(dataset_path, robot_name)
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
            ax.text(0.01, 0.01, "Source: Esri, Vantor, Earthstar Geographics, and the GIS User Community",
                    transform=ax.transAxes, fontsize=6, color='white',
                    bbox={'facecolor': 'black', 'alpha': 0.5, 'edgecolor': 'none', 'pad': 1})
            plt.show()

if __name__ == "__main__":
    main()
