import copy
import getpass
import numpy as np
import sys
from pathlib import Path
from PIL import Image
from robotdataprocess.data_loading.ConstellationDataLoaderSLAM import ConstellationDataLoaderSLAM
from robotdataprocess.data_loading.DataLoaderSLAM import DataLoaderSLAM
from robotdataprocess.data_types.PathData import PathData
from robotdataprocess.data_types.SLAMData import SLAMData
from robotdataprocess.utils.conversion_utils import dec_arr_to_float_arr
from robotdataprocess.utils.visualization_utils import download_satellite_image
import tempfile

sys.path.insert(0, str(Path('/home') / getpass.getuser() / 'Research' / 'ROMAN_DEVEL'))

def main():

    # Robot parameters
    robot_names = ["Go2", "Thunderstrike"]
    plot_robot_names = ["Thunderstrike", "Go2"]
    robot_labels = ["Quadrotor", "Unitree Go2"]
    robot_colors = ["#D53C34", "#2B5EC5"]
    drone_name = "Thunderstrike"

    # Dataset and method parameters
    dataset_version = "V1.3"
    method = "MG_TS_POA_POST_3r_SM"
    critical_invocation_params = {"use_lidar": False, "use_gt_odom": False}

    # Directories
    user = getpass.getuser()
    roman_root = Path('/home') / user / 'Research' / 'ROMAN_DEVEL'
    figures_dir = (Path('/home') / user / 'Research' / 'robotdataprocess' / 'figures'
                   / ('constellation_' + dataset_version))
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Data loading
    system_params = SLAMData.load_system_params(roman_root, "constellation", dataset_version, method)
    est_data_lst = SLAMData.load_est_data(roman_root, system_params, robot_names, critical_invocation_params)
    drone_est = est_data_lst[robot_names.index(drone_name)]
    data_dir = Path('/media') / user / 'T73'
    drone_gt: PathData = DataLoaderSLAM.load_ground_truth("constellation", dataset_version, data_dir, [drone_name])[0]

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

    # GNSS tracks and their ENU origin, only to place the satellite imagery
    gnss_list, origin = ConstellationDataLoaderSLAM._load_gnss_and_origin(
        str(ConstellationDataLoaderSLAM.get_path(dataset_version, data_dir)), robot_names)
    lat_lon = np.concatenate([dec_arr_to_float_arr(gnss.lat_lon_alt[:, :2]) for gnss in gnss_list])
    with tempfile.TemporaryDirectory() as tmp_dir:
        image_path = Path(tmp_dir) / 'satellite.png'
        # The wide margin keeps the rotated image covering the clean figure's view, which is fit to the trajectories
        x_edge_m, center_m = download_satellite_image(lat_lon, origin[:2], 60.0, image_path)
        plot_est_data_lst = [est_data_lst_start[robot_names.index(rn)] for rn in plot_robot_names]
        PathData.visualize_2D(plot_est_data_lst, [False, False], robot_colors, robot_labels,
                              save_path=str(figures_dir / f'traj_drone_start_anchored_{method}.pdf'), line_width=2.0,
                              background_image_path=str(image_path), background_image_x_edge=x_edge_m,
                              background_image_extent_offsets=center_m, label_suffixes=False, exact_est_colors=True)

        # Turn the clean figure's image and trajectories together about the image center; PIL's positive angle and
        # a positive ENU yaw are both counter-clockwise
        rotation_deg = 45.0
        rotated_image_path = Path(tmp_dir) / 'satellite_rotated.png'
        Image.open(image_path).rotate(rotation_deg, resample=Image.BICUBIC).save(rotated_image_path)
        theta = np.radians(rotation_deg)
        T_rotate = np.eye(4)
        T_rotate[:2, :2] = [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        T_rotate[:2, 3] = np.array(center_m) - T_rotate[:2, :2] @ np.array(center_m)
        rotated_est_data_lst = copy.deepcopy(plot_est_data_lst)
        for est_data in rotated_est_data_lst:
            est_data.apply_transformation_left_side(T_rotate)
            
        # Trim 15% off the top and bottom, as the rotated trajectories leave them empty
        PathData.visualize_2D(rotated_est_data_lst, [False, False], robot_colors, robot_labels,
                              save_path=str(figures_dir / f'traj_drone_start_anchored_{method}_clean.pdf'),
                              no_background=True, line_width=2.0, no_border=True,
                              google_maps_scale_bar=True, google_maps_scale_bar_loc="top-right",
                              background_image_path=str(rotated_image_path), background_image_x_edge=x_edge_m,
                              background_image_extent_offsets=center_m, label_suffixes=False, exact_est_colors=True,
                              only_type1_fonts=True, figsize=(9.0, 6.0),
                              ylim_crop_fraction=0.15, legend_patches_above=True)

if __name__ == "__main__":
    main()
