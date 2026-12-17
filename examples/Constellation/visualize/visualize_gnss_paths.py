import getpass
import numpy as np
from pathlib import Path
from robotdataprocess.data_loading.ConstellationDataLoaderSLAM import ConstellationDataLoaderSLAM
from robotdataprocess.data_loading.DataLoaderSLAM import DataLoaderSLAM
from robotdataprocess.data_types.PathData import PathData
from robotdataprocess.utils.conversion_utils import dec_arr_to_float_arr
from robotdataprocess.utils.visualization_utils import download_satellite_image
import tempfile

def main():
    """
    Loads the dog and drone GNSS tracks from the Constellation dataset, as MeronomyGraph's Constellation dataloader
    reads them, in the ENU frame its ground truth shares, and plots them in 2D over Esri satellite imagery and in 3D.
    """
    data_dir = Path('/media') / getpass.getuser() / 'T73'
    robot_names = ['Go2', 'Thunderstrike']
    dog_path, drone_path = DataLoaderSLAM.load_ground_truth("constellation", 'V1.0', data_dir, robot_names)
    gnss_list, origin = ConstellationDataLoaderSLAM._load_gnss_and_origin(
        str(ConstellationDataLoaderSLAM.get_path('V1.0', data_dir)), robot_names)

    all_lat_lon = np.concatenate([dec_arr_to_float_arr(gnss.lat_lon_alt[:, :2]) for gnss in gnss_list])
    with tempfile.TemporaryDirectory() as tmp_dir:
        image_path = Path(tmp_dir) / 'satellite.png'
        x_edge_m, center_m = download_satellite_image(all_lat_lon, origin[:2], 20.0, image_path)
        PathData.visualize_2D([dog_path, drone_path], [False, False], ['#1f77b4', '#ff7f0e'], ['Dog', 'Drone'],
                              line_width=2.0, background_image_path=str(image_path), background_image_x_edge=x_edge_m,
                              background_image_extent_offsets=center_m, label_suffixes=False,
                              exact_est_colors=True)

    dog_path.visualize_3D([drone_path], ['Dog', 'Drone'])

if __name__ == "__main__":
    main()
