from __future__ import annotations

import colorsys
import json
import matplotlib.colors as mcolors
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from pyproj import Transformer
from typing import List, Tuple, Union
import urllib.parse
import urllib.request


def build_color_palette(colorList: List[str]) -> List[List[Tuple[float, float, float]]]:
    """
    Converts a list of hex colors to per-color palettes with varying
    lightness.

    Args:
        colorList: Base colors as hex strings starting with #.

    Returns:
        One 20-entry list of (r, g, b) floats (0-1) per input color,
        evenly spaced from dark to light at the input color's hue/saturation.
    """
    paletteList = []
    for c in colorList:
        rgb = mcolors.to_rgb(c)
        h, _, s = colorsys.rgb_to_hls(*rgb)
        lightnesses = np.linspace(0.0, 1.0, 20)
        paletteList.append([colorsys.hls_to_rgb(h, li, s) for li in lightnesses])
    return paletteList

def darken_color(color, amount: float = 0.6) -> Tuple[float, float, float]:
    """
    Darkens a color by scaling down its HLS lightness.

    Args:
        color: Any matplotlib-recognized color (hex string, name, or RGB(A) tuple).
        amount: Factor applied to the color's lightness; lower values darken more.

    Returns:
        The darkened color as an (r, g, b) tuple of floats (0-1).
    """
    h, l, s = colorsys.rgb_to_hls(*mcolors.to_rgb(color))
    return colorsys.hls_to_rgb(h, l * amount, s)

def draw_background_image(ax: plt.Axes, background_image_path: str, background_image_x_edge: Union[float, None],
                           background_image_extent_offsets: Union[Tuple[float, float], None]) -> List[float]:
    """
    Loads and draws a background image onto ax. The image center is
    placed at world (x=0, y=0), unless background_image_extent_offsets
    shifts it elsewhere.

    Args:
        ax: Axes to draw onto.
        background_image_path: Path to the image file.
        background_image_x_edge: Distance in meters from image center to the x edge.
        background_image_extent_offsets: XY location where the image center should be placed,
            or None to leave it at world (x=0, y=0).

    Returns:
        The [x_min, x_max, y_min, y_max] extent (meters) the image was drawn at.

    Raises:
        ValueError: If background_image_x_edge is not provided.
    """
    if not background_image_x_edge:
        raise ValueError("Extent must be provided with Background image size via background_image_x_edge.")

    img = mpimg.imread(background_image_path)
    x_extent_meters = background_image_x_edge
    h, w = img.shape[0], img.shape[1]
    y_extent_meters = x_extent_meters / w * h
    x_offset, y_offset = background_image_extent_offsets if background_image_extent_offsets is not None else (0, 0)
    extent = [-x_extent_meters + x_offset, x_extent_meters + x_offset,
                -y_extent_meters + y_offset, y_extent_meters + y_offset]
    ax.imshow(img, extent=extent, origin="upper", alpha=1.0, zorder=0)
    return extent

def compute_bounds_and_aspect(xy_list: List[np.ndarray], target_ar: float = 1.5) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """
    Computes padded XY bounds across all given positions, then expands
    whichever axis is short so the bounds match target_ar.

    Args:
        xy_list: One (N, 2) array of XY positions per trajectory.
        target_ar: Desired width / height ratio of the bounds.

    Returns:
        ((x_min, x_max), (y_min, y_max))
    """
    all_x = np.concatenate([xy[:, 0] for xy in xy_list])
    all_y = np.concatenate([xy[:, 1] for xy in xy_list])
    padding_x = (all_x.max() - all_x.min()) * 0.05
    padding_y = (all_y.max() - all_y.min()) * 0.05
    x_min, x_max = all_x.min() - padding_x, all_x.max() + padding_x
    y_min, y_max = all_y.min() - padding_y, all_y.max() + padding_y

    current_width = x_max - x_min
    current_height = y_max - y_min
    current_ar = current_width / current_height

    if current_ar > target_ar:
        target_height = current_width / target_ar
        diff = target_height - current_height
        y_min -= diff / 2
        y_max += diff / 2
    elif current_ar < target_ar:
        target_width = current_height * target_ar
        diff = target_width - current_width
        x_min -= diff / 2
        x_max += diff / 2

    return (x_min, x_max), (y_min, y_max)

def download_satellite_image(lat_lon: np.ndarray, origin_lat_lon: np.ndarray, margin_m: float,
                             image_path: Path) -> Tuple[float, Tuple[float, float]]:
    """
    Downloads USGS National Map NAIP Plus orthoimagery covering ``lat_lon`` plus a margin, as a north-up PNG with
    square pixels, and returns where it lies in the ENU frame centered at ``origin_lat_lon``. This imagery is free
    and in the U.S. public domain, with credit requested but not required
    (https://www.usgs.gov/faqs/what-are-terms-uselicensing-map-services-and-data-national-map,
    https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits,
    https://www.usgs.gov/faqs/are-usgs-reportspublications-copyrighted), except Alaska and pre-2017 Hawaii
    orthoimagery, which are or were commercially licensed
    (https://www.usgs.gov/faqs/are-usgs-topographic-maps-copyrighted).

    Args:
        lat_lon (np.ndarray): (N, 2) latitude and longitude (deg) of the points the image must cover.
        origin_lat_lon (np.ndarray): Latitude and longitude (deg) of the ENU frame origin.
        margin_m (float): Extra imagery to include on each side of the points, in meters.
        image_path (Path): Where to save the PNG.
    Returns:
        Tuple[float, Tuple[float, float]]: The image's half-width (m) and its center (east, north) in meters, as
            expected by ``PathData.visualize_2D``'s ``background_image_x_edge`` and
            ``background_image_extent_offsets``.
    Raises:
        ValueError: If no imagery covers the box (it only covers the U.S.), or any of it is from Alaska, or from
            Hawaii before 2017 or of unknown year.

    Warning:
        This function has not been human verified yet.
    """
    # Web Mercator is conformal and north-up, but stretches true meters by 1/cos(latitude)
    to_mercator: Transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    x, y = to_mercator.transform(lat_lon[:, 1], lat_lon[:, 0])
    x0, y0 = to_mercator.transform(origin_lat_lon[1], origin_lat_lon[0])
    meters_per_mercator: float = np.cos(np.radians(origin_lat_lon[0]))
    margin: float = margin_m / meters_per_mercator
    xmin, xmax, ymin, ymax = x.min() - margin, x.max() + margin, y.min() - margin, y.max() + margin
    bbox: str = f'{xmin},{ymin},{xmax},{ymax}'
    service_url: str = 'https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer/'

    # Check the source rasters under the box (Category 1; Category 2 are overviews) are covered and usable for free
    query_params: dict = {'where': 'Category=1', 'geometry': bbox, 'geometryType': 'esriGeometryEnvelope',
                          'inSR': 3857, 'spatialRel': 'esriSpatialRelIntersects', 'outFields': 'State,Year',
                          'returnGeometry': 'false', 'f': 'json'}
    with urllib.request.urlopen(service_url + 'query?' + urllib.parse.urlencode(query_params), timeout=60) as response:
        rasters: List[dict] = [feature['attributes'] for feature in json.load(response)['features']]
    if not rasters:
        raise ValueError("No NAIP Plus imagery covers this area; it only covers the U.S.")
    for raster in rasters:
        if raster['State'] == 'AK':
            raise ValueError("This area includes Alaska orthoimagery, which is commercially licensed.")
        if raster['State'] == 'HI' and (raster['Year'] is None or raster['Year'] < 2017):
            raise ValueError(f"This area includes Hawaii orthoimagery from {raster['Year']}, which may be "
                             f"commercially licensed (Hawaii orthoimagery was until 2016).")

    # Request an image whose shape matches the box, at most 1600 px on its longer side, then use the extent the
    # server actually returned. Asking for finer than NAIP Plus's 0.3 m pixels only upsamples, so small boxes get
    # fewer pixels instead
    resolution: float = max(xmax - xmin, ymax - ymin) / 1600
    resolution = max(resolution, 0.3)
    width_px: int = round((xmax - xmin) / resolution)
    height_px: int = round((ymax - ymin) / resolution)
    params: dict = {'bbox': bbox, 'bboxSR': 3857, 'imageSR': 3857,
                    'size': f'{width_px},{height_px}', 'format': 'png', 'f': 'json'}
    url: str = service_url + 'exportImage?' + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=60) as response:
        result: dict = json.load(response)
    urllib.request.urlretrieve(result['href'], image_path)

    extent: dict = result['extent']
    x_edge_m: float = (extent['xmax'] - extent['xmin']) / 2 * meters_per_mercator
    center_m: Tuple[float, float] = (((extent['xmin'] + extent['xmax']) / 2 - x0) * meters_per_mercator,
                                     ((extent['ymin'] + extent['ymax']) / 2 - y0) * meters_per_mercator)
    return x_edge_m, center_m

