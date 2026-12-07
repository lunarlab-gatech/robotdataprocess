import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from robotdataprocess.data_types.PathData import PathData
from robotdataprocess.utils.conversion_utils import dec_arr_to_float_arr
from robotdataprocess.utils.visualization_utils import add_satellite_attribution, download_satellite_image
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).parent.parent / 'results'))
from results_ROMAN import gnss_to_gt_data_ROMAN, load_gnss_ROMAN

def main():
    """
    Loads the dog and drone GNSS tracks from the Constellation dataset, as MeronomyGraph's Constellation dataloader
    reads them, in the ENU frame its ground truth shares, and plots them in 2D over Esri satellite imagery and in 3D.
    """
    gnss_list, origin = load_gnss_ROMAN('V1.0', ['Go2', 'Thunderstrike'])
    dog_path, drone_path = gnss_to_gt_data_ROMAN(gnss_list, origin)

    all_lat_lon = np.concatenate([dec_arr_to_float_arr(gnss.lat_lon_alt[:, :2]) for gnss in gnss_list])
    with tempfile.TemporaryDirectory() as tmp_dir:
        image_path = Path(tmp_dir) / 'satellite.png'
        x_edge_m, center_m = download_satellite_image(all_lat_lon, origin[:2], 20.0, image_path)
        _, ax = plt.subplots()
        PathData.visualize_2D([dog_path, drone_path], [False, False], ['#1f77b4', '#ff7f0e'], ['Dog', 'Drone'],
                              line_width=2.0, background_image_path=str(image_path), background_image_x_edge=x_edge_m,
                              background_image_extent_offsets=center_m, ax=ax, label_suffixes=False,
                              exact_est_colors=True)
        add_satellite_attribution(ax, 6)
        plt.show()

    dog_path.visualize_3D([drone_path], ['Dog', 'Drone'])

if __name__ == "__main__":
    main()
