import copy
import getpass
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import sys
from pathlib import Path
from PIL import Image
from robotdataprocess.data_types.OdometryData import OdometryData
from robotdataprocess.data_types.PathData import PathData
from robotdataprocess.data_types.SLAMData import SLAMData
from robotdataprocess.utils.conversion_utils import dec_arr_to_float_arr
from robotdataprocess.utils.visualization_utils import download_satellite_image
import tempfile
from typing import List, Tuple

sys.path.insert(0, str(Path('/home') / getpass.getuser() / 'Research' / 'ROMAN_DEVEL'))
sys.path.insert(0, str(Path(__file__).parent))
from MeronomyGraph.data_loading.constellation import ConstellationDataLoaderSLAM
from results_ROMAN import load_gt_data_ROMAN

def plot_on_satellite(est_data_lst: List[OdometryData], robot_labels: List[str], robot_colors: List[str],
                      image_path: Path, x_edge_m: float, center_m: Tuple[float, float], save_path: Path,
                      clean_style: bool) -> None:
    """
    Plots every robot's estimate over the satellite image, with the legend in est_data_lst order. ``clean_style``
    matches SLAMEvaluator's all_methods_clean figures: LaTeX text (Type 1 fonts only), no axes, a scale bar, and a
    frameless one-row legend of color patches above the plot.

    Args:
        est_data_lst (List[OdometryData]): Each robot's estimate, already in the ENU frame.
        robot_labels (List[str]): Each robot's legend label, in est_data_lst order.
        robot_colors (List[str]): Each robot's hex color, in est_data_lst order.
        image_path (Path): The satellite PNG from download_satellite_image.
        x_edge_m (float): The image's half-width (m), from download_satellite_image.
        center_m (Tuple[float, float]): The image's center (east, north) in meters, from download_satellite_image.
        save_path (Path): Where the figure is saved as a PDF.
        clean_style (bool): If true, draw in the all_methods_clean style instead of the default.
    """
    rc_overrides = {}
    if clean_style:
        rc_overrides = {"text.usetex": True, "font.family": "sans-serif",
                        "text.latex.preamble": r"\usepackage{helvet}\renewcommand{\familydefault}{\sfdefault}"}
    with plt.rc_context(rc_overrides):
        fig, ax = plt.subplots(figsize=(9, 6) if clean_style else None)
        PathData.visualize_2D(est_data_lst, [False] * len(est_data_lst), robot_colors, robot_labels,
                              line_width=2.0, background_image_path=str(image_path), background_image_x_edge=x_edge_m,
                              background_image_extent_offsets=center_m, ax=ax, label_suffixes=False,
                              exact_est_colors=True, no_background=clean_style, no_border=clean_style,
                              google_maps_scale_bar=clean_style, google_maps_scale_bar_loc="top-right",
                              legend=not clean_style)
        if clean_style:
            # Trim 15% off the top and bottom, as the rotated trajectories leave them empty; the scale bar's length
            # depends only on the x range, so it stays correct
            y_min, y_max = ax.get_ylim()
            ax.set_ylim(y_min + 0.15 * (y_max - y_min), y_max - 0.15 * (y_max - y_min))
            ax.legend([Patch(facecolor=color, edgecolor="none") for color in robot_colors], robot_labels,
                      loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(robot_labels), frameon=False,
                      fontsize=13)
        ax.text(0.01, 0.01, "Source: Esri, Vantor, Earthstar Geographics, and the GIS User Community",
                transform=ax.transAxes, fontsize=12 if clean_style else 6, color='white',
                bbox={'facecolor': 'black', 'alpha': 0.5, 'edgecolor': 'none', 'pad': 1})
        fig.savefig(str(save_path), format="pdf", bbox_inches="tight", pad_inches=0)

def main():
    robot_names = ["Go2", "Thunderstrike"]
    plot_robot_names = ["Thunderstrike", "Go2"]
    robot_labels = ["Quadrotor", "Unitree Go2"]
    robot_colors = ["#D53C34", "#2B5EC5"]
    drone_name = "Thunderstrike"
    dataset_version = "V1.3"
    method = "MG_TS_POA_POST_3r_SM"
    user = getpass.getuser()
    roman_root = Path('/home') / user / 'Research' / 'ROMAN_DEVEL'
    dataset_path = str(Path('/media') / user / 'T73' / 'Constellation_Dataset' / dataset_version)
    critical_invocation_params = {"use_lidar": False, "use_gt_odom": False}
    figures_dir = (Path('/home') / user / 'Research' / 'robotdataprocess' / 'figures'
                   / ('constellation_' + dataset_version))
    figures_dir.mkdir(parents=True, exist_ok=True)

    system_params = SLAMData.load_system_params(roman_root, "constellation", dataset_version, method)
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

    lat_lon = np.concatenate([
        dec_arr_to_float_arr(ConstellationDataLoaderSLAM._load_gnss(dataset_path, rn).lat_lon_alt[:, :2])
        for rn in robot_names])
    with tempfile.TemporaryDirectory() as tmp_dir:
        image_path = Path(tmp_dir) / 'satellite.png'
        # The wide margin keeps the rotated image covering the clean figure's view, which is fit to the trajectories
        x_edge_m, center_m = download_satellite_image(lat_lon,
                                                      ConstellationDataLoaderSLAM._enu_origin(dataset_path)[:2],
                                                      60.0, image_path)
        plot_est_data_lst = [est_data_lst_start[robot_names.index(rn)] for rn in plot_robot_names]
        plot_on_satellite(plot_est_data_lst, robot_labels, robot_colors, image_path, x_edge_m, center_m,
                          figures_dir / f'traj_drone_start_anchored_{method}.pdf', clean_style=False)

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
        plot_on_satellite(rotated_est_data_lst, robot_labels, robot_colors, rotated_image_path, x_edge_m, center_m,
                          figures_dir / f'traj_drone_start_anchored_{method}_clean.pdf', clean_style=True)
        plt.show()

if __name__ == "__main__":
    main()
