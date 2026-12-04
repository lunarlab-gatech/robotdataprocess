import copy
import getpass
import matplotlib.pyplot as plt
import numpy as np
import sys
from pathlib import Path
from robotdataprocess.data_types.OdometryData import OdometryData
from robotdataprocess.data_types.PathData import PathData
from robotdataprocess.data_types.SLAMData import SLAMData
from robotdataprocess.utils.conversion_utils import dec_arr_to_float_arr
from robotdataprocess.utils.visualization_utils import download_satellite_image
import tempfile
from typing import List, Tuple

sys.path.insert(0, str(Path('/home') / getpass.getuser() / 'Research' / 'ROMAN_DEVEL'))
sys.path.insert(0, str(Path(__file__).parent))
from MeronomyGraph.data_loading.techtower import TechTowerDataLoaderSLAM
from results_ROMAN import load_gt_data_ROMAN, make_viz_config

def plot_on_satellite(drone_gt: PathData, est_data_lst: List[OdometryData], robot_names: List[str], drone_name: str,
                      est_label: str, title: str, image_path: Path, x_edge_m: float,
                      center_m: Tuple[float, float]) -> None:
    """
    Plots the drone's GPS and every robot's estimate over the satellite image, in each robot's TechTower color.

    Args:
        drone_gt (PathData): The drone's GPS track.
        est_data_lst (List[OdometryData]): Each robot's estimate, in robot_names order, already in the ENU frame.
        robot_names (List[str]): Robot names, e.g. ["Go2", "Thunderstrike"].
        drone_name (str): Which of robot_names is the drone.
        est_label (str): Appended to each robot's name in the legend.
        title (str): The axes title, naming how the estimates were placed in the ENU frame.
        image_path (Path): The satellite PNG from download_satellite_image.
        x_edge_m (float): The image's half-width (m), from download_satellite_image.
        center_m (Tuple[float, float]): The image's center (east, north) in meters, from download_satellite_image.
    """
    viz = make_viz_config()
    colors = [viz.robot_name_to_color[viz.name_map[rn]] for rn in robot_names]
    _, ax = plt.subplots()
    PathData.visualize_2D([drone_gt] + est_data_lst, [True] + [False] * len(est_data_lst),
                          [colors[robot_names.index(drone_name)]] + colors,
                          [drone_name + ' GPS'] + [rn + ' ' + est_label for rn in robot_names],
                          line_width=2.0, background_image_path=str(image_path), background_image_x_edge=x_edge_m,
                          background_image_extent_offsets=center_m, ax=ax, label_suffixes=False,
                          exact_est_colors=True)
    ax.set_title(title)
    ax.text(0.01, 0.01, "Source: Esri, Vantor, Earthstar Geographics, and the GIS User Community",
            transform=ax.transAxes, fontsize=6, color='white',
            bbox={'facecolor': 'black', 'alpha': 0.5, 'edgecolor': 'none', 'pad': 1})

def main():
    robot_names = ["Go2", "Thunderstrike"]
    drone_name = "Thunderstrike"
    dataset_version = "V1.3"
    method = "MG_TS_POA_POST_3r_SM"
    user = getpass.getuser()
    roman_root = Path('/home') / user / 'Research' / 'ROMAN_DEVEL'
    dataset_path = str(Path('/media') / user / 'T73' / 'TechTower_Dataset' / dataset_version)
    critical_invocation_params = {"use_lidar": False, "use_gt_odom": False}

    system_params = SLAMData.load_system_params(roman_root, "techtower", dataset_version, method)
    est_data_lst = SLAMData.load_est_data(roman_root, system_params, robot_names, critical_invocation_params)
    drone_est = est_data_lst[robot_names.index(drone_name)]
    drone_gt = load_gt_data_ROMAN(dataset_version, [drone_name])[0]

    # GNSS has no orientation, so only ATE is meaningful (rotation errors and RTE need GT orientations)
    drone_est_align, drone_gt_synced = PathData.align(drone_gt, drone_est, max_diff=0.1)
    metrics_dictionary = PathData.calculate_traj_errors(drone_gt_synced, drone_est_align)
    print("Robot: ", drone_name, "RMS ATE: ", metrics_dictionary.APE.translation_part.rmse)

    # Move every robot's estimate by the drone's alignment, so the UGV is placed only through the drone
    T_drone = PathData.compute_alignment(drone_gt, drone_est, max_diff=0.1)
    for est_data in est_data_lst:
        est_data.apply_transformation_left_side(T_drone)

    # Then shift so the drone's first time-synced estimate sits on its GPS fix; GPS has no heading, so the alignment's
    # rotation is kept
    T_start = np.eye(4)
    T_start[:3, 3] = (dec_arr_to_float_arr(drone_gt_synced.positions[0])
                      - dec_arr_to_float_arr(drone_est_align.positions[0]))
    est_data_lst_start = copy.deepcopy(est_data_lst)
    for est_data in est_data_lst_start:
        est_data.apply_transformation_left_side(T_start)
    drone_est_align.apply_transformation_left_side(T_start)
    start_metrics_dictionary = PathData.calculate_traj_errors(drone_gt_synced, drone_est_align)
    print("Robot: ", drone_name, "RMS ATE (Start-Anchored): ", start_metrics_dictionary.APE.translation_part.rmse)

    lat_lon = np.concatenate([dec_arr_to_float_arr(TechTowerDataLoaderSLAM._load_gnss(dataset_path, rn).lat_lon_alt[:, :2])
                              for rn in robot_names])
    with tempfile.TemporaryDirectory() as tmp_dir:
        image_path = Path(tmp_dir) / 'satellite.png'
        x_edge_m, center_m = download_satellite_image(lat_lon, TechTowerDataLoaderSLAM._enu_origin(dataset_path)[:2],
                                                      20.0, image_path)
        plot_on_satellite(drone_gt_synced, est_data_lst, robot_names, drone_name, method, 'Drone-Aligned',
                          image_path, x_edge_m, center_m)
        plot_on_satellite(drone_gt_synced, est_data_lst_start, robot_names, drone_name, method,
                          'Drone Start-Anchored', image_path, x_edge_m, center_m)
        plt.show()

if __name__ == "__main__":
    main()
