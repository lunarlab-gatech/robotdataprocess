import getpass
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from pyproj import Transformer
from robotdataprocess.data_types.GNSSData import GNSSData
from robotdataprocess.data_types.PathData import PathData
from robotdataprocess.utils.conversion_utils import dec_arr_to_float_arr
import tempfile
from typing import Tuple
import urllib.parse
import urllib.request

def download_satellite_image(lat_lon: np.ndarray, origin_lat_lon: np.ndarray, margin_m: float,
                             image_path: Path) -> Tuple[float, Tuple[float, float]]:
    """
    Downloads Esri World Imagery covering ``lat_lon`` plus a margin, as a north-up PNG with square pixels, and
    returns where it lies in the ENU frame centered at ``origin_lat_lon``. Figures using it must credit "Source:
    Esri, Vantor, Earthstar Geographics, and the GIS User Community".

    Args:
        lat_lon (np.ndarray): (N, 2) latitude and longitude (deg) of the points the image must cover.
        origin_lat_lon (np.ndarray): Latitude and longitude (deg) of the ENU frame origin.
        margin_m (float): Extra imagery to include on each side of the points, in meters.
        image_path (Path): Where to save the PNG.
    Returns:
        Tuple[float, Tuple[float, float]]: The image's half-width (m) and its center (east, north) in meters, as
            expected by ``PathData.visualize_2D``'s ``background_image_x_edge`` and
            ``background_image_extent_offsets``.
    """
    # Web Mercator is conformal and north-up, but stretches true meters by 1/cos(latitude)
    to_mercator: Transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    x, y = to_mercator.transform(lat_lon[:, 1], lat_lon[:, 0])
    x0, y0 = to_mercator.transform(origin_lat_lon[1], origin_lat_lon[0])
    meters_per_mercator: float = np.cos(np.radians(origin_lat_lon[0]))
    margin: float = margin_m / meters_per_mercator
    xmin, xmax, ymin, ymax = x.min() - margin, x.max() + margin, y.min() - margin, y.max() + margin

    # Request an image whose shape matches the box, then use the extent the server actually returned
    width_px: int = 1600
    height_px: int = round(width_px * (ymax - ymin) / (xmax - xmin))
    params: dict = {'bbox': f'{xmin},{ymin},{xmax},{ymax}', 'bboxSR': 3857, 'imageSR': 3857,
                    'size': f'{width_px},{height_px}', 'format': 'png', 'f': 'json'}
    url: str = ('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?'
                + urllib.parse.urlencode(params))
    with urllib.request.urlopen(url, timeout=60) as response:
        result: dict = json.load(response)
    urllib.request.urlretrieve(result['href'], image_path)

    extent: dict = result['extent']
    x_edge_m: float = (extent['xmax'] - extent['xmin']) / 2 * meters_per_mercator
    center_m: Tuple[float, float] = (((extent['xmin'] + extent['xmax']) / 2 - x0) * meters_per_mercator,
                                     ((extent['ymin'] + extent['ymax']) / 2 - y0) * meters_per_mercator)
    return x_edge_m, center_m

def main():
    """
    Loads the dog and drone GNSS tracks (recorded with Open GPX Tracker for iOS) from the TechTower dataset,
    converts both to PathData in one shared ENU frame centered at the drone's first fix, and plots them in 2D over
    Esri satellite imagery and in 3D.
    """
    user = getpass.getuser()
    data_dir = Path('/media') / user / 'T73' / 'TechTower_Dataset' / 'V1.0' / 'data'

    dog = GNSSData.from_gpx(data_dir / 'dog.gpx', 'dog_gnss', GNSSData.AltitudeReference.GEOID_EGM2008)
    drone = GNSSData.from_gpx(data_dir / 'drone.gpx', 'drone_gnss', GNSSData.AltitudeReference.GEOID_EGM2008)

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
