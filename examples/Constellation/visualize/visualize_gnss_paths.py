import getpass
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from robotdataprocess.data_types.GNSSData import GNSSData
from robotdataprocess.data_types.PathData import PathData
from robotdataprocess.utils.conversion_utils import dec_arr_to_float_arr
from robotdataprocess.utils.visualization_utils import download_satellite_image
import tempfile

def main():
    """
    Loads the dog and drone GNSS tracks (recorded with Open GPX Tracker for iOS) from the Constellation dataset,
    converts both to PathData in one shared ENU frame centered at the drone's first fix, and plots them in 2D over
    Esri satellite imagery and in 3D.
    """
    user = getpass.getuser()
    data_dir = Path('/media') / user / 'T73' / 'Constellation_Dataset' / 'V1.0' / 'data'

    dog = GNSSData.from_gpx(data_dir / 'Go2.gpx', 'dog_gnss', GNSSData.AltitudeReference.GEOID_EGM2008)
    drone = GNSSData.from_gpx(data_dir / 'Thunderstrike.gpx', 'drone_gnss', GNSSData.AltitudeReference.GEOID_EGM2008)

    # Median of the first fixes, as the very first fix can be a startup outlier
    origin = np.median(dec_arr_to_float_arr(drone.lat_lon_alt[:10]), axis=0)
    dog_path = dog.to_PathData('enu', origin)
    drone_path = drone.to_PathData('enu', origin)

    all_lat_lon = dec_arr_to_float_arr(np.concatenate((dog.lat_lon_alt[:, :2], drone.lat_lon_alt[:, :2])))
    with tempfile.TemporaryDirectory() as tmp_dir:
        image_path = Path(tmp_dir) / 'satellite.png'
        x_edge_m, center_m = download_satellite_image(all_lat_lon, origin[:2], 20.0, image_path)
        _, ax = plt.subplots()
        PathData.visualize_2D([dog_path, drone_path], [False, False], ['#1f77b4', '#ff7f0e'], ['Dog', 'Drone'],
                              line_width=2.0, background_image_path=str(image_path), background_image_x_edge=x_edge_m,
                              background_image_extent_offsets=center_m, ax=ax, label_suffixes=False,
                              exact_est_colors=True)
        ax.text(0.01, 0.01, "Source: Esri, Vantor, Earthstar Geographics, and the GIS User Community",
                transform=ax.transAxes, fontsize=6, color='white',
                bbox={'facecolor': 'black', 'alpha': 0.5, 'edgecolor': 'none', 'pad': 1})
        plt.show()

    dog_path.visualize_3D([drone_path], ['Dog', 'Drone'])

if __name__ == "__main__":
    main()
