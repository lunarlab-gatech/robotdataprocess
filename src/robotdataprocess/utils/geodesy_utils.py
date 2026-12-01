from .conversion_utils import dec_arr_to_float_arr
import numpy as np
import pyproj
from pyproj import Transformer

def geodetic_to_ecef(lat_lon_alt: np.ndarray) -> np.ndarray:
    """
    Converts WGS-84 geodetic coordinates to Earth-Centered, Earth-Fixed (ECEF) coordinates.

    Args:
        lat_lon_alt (np.ndarray): (N, 3) array of latitude (deg), longitude (deg), and height above the
            WGS-84 ellipsoid (m). Decimal object arrays are accepted.
    Returns:
        np.ndarray: (N, 3) float64 array of ECEF x, y, z in meters.
    """
    lla: np.ndarray = dec_arr_to_float_arr(lat_lon_alt)

    # EPSG:4979 is WGS-84 latitude/longitude/ellipsoid height, EPSG:4978 is WGS-84 ECEF
    transformer: Transformer = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
    x, y, z = transformer.transform(lla[:, 1], lla[:, 0], lla[:, 2], errcheck=True)
    return np.column_stack((x, y, z))

def ecef_to_enu(ecef: np.ndarray, origin_lat_lon_alt: np.ndarray) -> np.ndarray:
    """
    Converts ECEF coordinates to a local East-North-Up (ENU) frame centered at a WGS-84 geodetic origin.

    Args:
        ecef (np.ndarray): (N, 3) array of ECEF x, y, z in meters.
        origin_lat_lon_alt (np.ndarray): Latitude (deg), longitude (deg), and height above the WGS-84
            ellipsoid (m) of the ENU frame origin. Decimal object arrays are accepted.
    Returns:
        np.ndarray: (N, 3) float64 array of east, north, up in meters.
    """
    origin: np.ndarray = dec_arr_to_float_arr(origin_lat_lon_alt).reshape(3)

    # PROJ's topocentric conversion maps ECEF to east/north/up about a geodetic origin on the WGS-84 ellipsoid
    transformer: Transformer = Transformer.from_pipeline(
        f"+proj=topocentric +ellps=WGS84 +lat_0={origin[0]} +lon_0={origin[1]} +h_0={origin[2]}")
    e, n, u = transformer.transform(ecef[:, 0], ecef[:, 1], ecef[:, 2], errcheck=True)
    return np.column_stack((e, n, u))

def geoid_to_ellipsoid_height(lat_lon_alt: np.ndarray, geoid_epsg: int) -> np.ndarray:
    """
    Converts heights above a geoid model (≈ mean sea level) to heights above the WGS-84 ellipsoid. PROJ network
    access is enabled only during the conversion, so the geoid grid is fetched from cdn.proj.org and cached on
    first use; ``only_best`` makes PROJ raise instead of silently skipping the correction if the grid is unavailable.

    Args:
        lat_lon_alt (np.ndarray): (N, 3) array of latitude (deg), longitude (deg), and height above the geoid (m).
            Decimal object arrays are accepted.
        geoid_epsg (int): EPSG code of the geoid's height system (e.g. 3855 for EGM2008, 5773 for EGM96).
    Returns:
        np.ndarray: (N, 3) float64 array of latitude (deg), longitude (deg), and height above the WGS-84
            ellipsoid (m).
    Raises:
        pyproj.exceptions.ProjError: If the geoid grid is not cached and cannot be downloaded.
    """
    lla: np.ndarray = dec_arr_to_float_arr(lat_lon_alt)

    # Convert from WGS-84 latitude/longitude with geoid height to EPSG:4979 (WGS-84 ellipsoid height)
    was_network_enabled: bool = pyproj.network.is_network_enabled()
    pyproj.network.set_network_enabled(True)
    try:
        transformer: Transformer = Transformer.from_crs(f"EPSG:4326+{geoid_epsg}", "EPSG:4979", always_xy=True,
                                                        only_best=True)
        lon, lat, h = transformer.transform(lla[:, 1], lla[:, 0], lla[:, 2], errcheck=True)
    finally:
        pyproj.network.set_network_enabled(was_network_enabled)
    return np.column_stack((lat, lon, h))
