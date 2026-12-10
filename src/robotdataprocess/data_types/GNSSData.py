from ..utils.conversion_utils import col_to_dec_arr
from .Data import CoordinateFrame
from decimal import Decimal
from enum import Enum
from ..utils.geodesy_utils import ecef_to_enu, geodetic_to_ecef, geoid_to_ellipsoid_height
import numpy as np
from numpy.typing import NDArray
from .PathData import PathData
from pathlib import Path
from ..ros.Ros2BagWrapper import Ros2BagWrapper
# from rosbags.rosbag1 import Reader as Reader1
from rosbags.rosbag2 import Reader as Reader2
# from rosbags.typesys import Stores, get_typestore
from rosbags.typesys.store import Typestore
from .SequentialData.SequentialData import SequentialData
from ..utils.time_utils import iso8601_utc_to_decimal
# import tqdm
from typeguard import typechecked
from typing import List, Optional, Tuple, Union
import xml.etree.ElementTree as ET

@typechecked
class GNSSData(SequentialData):
    """
    GNSS position data with latitude/longitude/altitude and optional fix type and satellite count.

    Attributes:
        lat_lon_alt: (N, 3) array of latitude (deg), longitude (deg), and altitude (m) above the surface given
            by ``altitude_reference``. Latitude and longitude are assumed to be in the WGS-84 datum.
        altitude_reference: The ``GNSSData.AltitudeReference`` surface that altitudes are measured from.
        fix: (N,) array of ``GNSSData.FixType`` per point, or None if fix types are unavailable.
        sat: (N,) array of the number of satellites used per point, or None if counts are unavailable.
    """

    class FixType(Enum):
        """ Define GNSS fix types """
        NO_FIX = 0   # Not enough satellites for a position solution
        TWO_D = 1    # Latitude/longitude only (3 satellites); altitude is assumed or held fixed
        THREE_D = 2  # Latitude/longitude/altitude (4+ satellites)
        DGPS = 3     # 3D fix improved with differential corrections from a reference station or SBAS
        PPS = 4      # 3D fix from the encrypted military Precise Positioning Service (P(Y) code)

        @classmethod
        def from_gpx_str(cls, fix_str: str) -> 'GNSSData.FixType':
            """ Maps a GPX <fix> string ('none', '2d', '3d', 'dgps', 'pps') to a FixType. """
            gpx_to_fix: dict = {'none': cls.NO_FIX, '2d': cls.TWO_D, '3d': cls.THREE_D, 'dgps': cls.DGPS,
                                'pps': cls.PPS}
            if fix_str not in gpx_to_fix:
                raise ValueError(f"Invalid GPX <fix> value {fix_str!r}; expected one of {list(gpx_to_fix)}.")
            return gpx_to_fix[fix_str]

    class AltitudeReference(Enum):
        """ Surfaces that altitudes can be measured from; geoid models approximate mean sea level """
        ELLIPSOID = 0
        GEOID_EGM2008 = 1
        GEOID_EGM96 = 2
        UNKNOWN = 3

    # Define GNSS-specific data attributes
    lat_lon_alt: NDArray
    altitude_reference: 'GNSSData.AltitudeReference'
    fix: Optional[NDArray]
    sat: Optional[NDArray]
    # TODO: Restore with from_ros1_bag once it is tested
    # position_covariance: NDArray
    # position_covariance_type: NDArray
    # status: NDArray
    # service: NDArray

    @typechecked
    def __init__(self, frame_id: str, timestamps: Union[np.ndarray, list], lat_lon_alt: Union[np.ndarray, list],
                 altitude_reference: 'GNSSData.AltitudeReference', fix: Optional[Union[np.ndarray, list]] = None,
                 sat: Optional[Union[np.ndarray, list]] = None):

        # Copy initial values into attributes
        super().__init__(frame_id, timestamps)
        self.lat_lon_alt = col_to_dec_arr(np.asarray(lat_lon_alt, dtype=object))
        self.altitude_reference = altitude_reference
        self.fix = None if fix is None else np.asarray(fix, dtype=object)
        self.sat = None if sat is None else np.asarray(sat, dtype=int)

        # Check to ensure that all arrays have same length
        per_point_arrays: List[np.ndarray] = [a for a in (self.lat_lon_alt, self.fix, self.sat) if a is not None]
        if any(len(a) != len(self.timestamps) for a in per_point_arrays):
            raise ValueError("Lengths of timestamp, lat_lon_alt, fix, and sat arrays are not equal!")

    def _invalidate_cache(self):
        """ Hook for subclasses to clear cached data after mutations. GNSSData adds no caches of its own. """
        super()._invalidate_cache()

    def __eq__(self, other) -> bool:
        parent_result = super().__eq__(other)
        if parent_result is not True:
            return parent_result
        if not np.array_equal(self.lat_lon_alt, other.lat_lon_alt):
            print(f"  [__eq__] lat_lon_alt not equal")
            return False
        if self.altitude_reference != other.altitude_reference:
            print(f"  [__eq__] altitude_reference: {self.altitude_reference} != {other.altitude_reference}")
            return False
        if not np.array_equal(self.fix, other.fix):
            print(f"  [__eq__] fix not equal")
            return False
        if not np.array_equal(self.sat, other.sat):
            print(f"  [__eq__] sat not equal")
            return False
        return True

    # =========================================================================
    # ============================ Class Methods ==============================
    # =========================================================================

    @classmethod
    @typechecked
    def from_gpx(cls, gpx_path: Union[Path, str], frame_id: str,
                 altitude_reference: 'GNSSData.AltitudeReference') -> 'GNSSData':
        """
        Creates a class structure from a GPX 1.1 file containing a single track segment. Only ``<trkpt>``
        elements are loaded; waypoints (``<wpt>``), routes (``<rte>``/``<rtept>``), and track point children
        other than ``<ele>``, ``<time>``, ``<fix>``, and ``<sat>`` (e.g. ``<hdop>``, ``<extensions>``) are
        ignored. GPX does not record what ``<ele>`` is measured from, so the caller must provide it.

        Args:
            gpx_path (Path | str): Path to the .gpx file.
            frame_id (str): The frame where this GNSS data was collected.
            altitude_reference (GNSSData.AltitudeReference): Surface that ``<ele>`` is measured from.
        Returns:
            GNSSData: Instance of this class.
        Raises:
            ValueError: If the file is not GPX 1.1, has more than one ``<trk>`` or ``<trkseg>``, has no track
                points, a point is missing ``<time>`` or ``<ele>``, a time is not UTC (``Z`` suffix), a ``<fix>``
                is invalid, or only some points have ``<fix>`` or ``<sat>``.
        """

        # Ensure the file declares the GPX 1.1 namespace, which ElementTree prefixes to tags as "{uri}"
        gpx_ns: str = 'http://www.topografix.com/GPX/1/1'
        ns: dict = {'gpx': gpx_ns}
        root: ET.Element = ET.parse(Path(gpx_path)).getroot()
        if root.tag != '{' + gpx_ns + '}gpx':
            raise ValueError(f"Only GPX 1.1 files are supported, but the root element is {root.tag!r}.")

        # Require a single track with a single continuous segment of at least one point
        num_trks: int = len(root.findall('gpx:trk', ns))
        num_trksegs: int = len(root.findall('gpx:trk/gpx:trkseg', ns))
        if num_trks > 1 or num_trksegs > 1:
            raise ValueError(f"Expected a single <trk> with a single <trkseg>, but found {num_trks} <trk> "
                             f"and {num_trksegs} <trkseg> in {gpx_path}.")
        trkpts: List[ET.Element] = root.findall('gpx:trk/gpx:trkseg/gpx:trkpt', ns)
        if not trkpts:
            raise ValueError(f"GPX file {gpx_path} has no <trkpt> elements.")

        # Extract the values from each track point
        timestamps: List[Decimal] = []
        lat_lon_alt: List[List[Decimal]] = []
        fix_strs: List[Optional[str]] = []
        sat_strs: List[Optional[str]] = []
        for i, trkpt in enumerate(trkpts):
            time_str: Optional[str] = trkpt.findtext('gpx:time', namespaces=ns)
            if time_str is None:
                raise ValueError(f"<trkpt> {i} is missing <time>.")
            ele_str: Optional[str] = trkpt.findtext('gpx:ele', namespaces=ns)
            if ele_str is None:
                raise ValueError(f"<trkpt> {i} is missing <ele>.")
            timestamps.append(iso8601_utc_to_decimal(time_str))
            lat_lon_alt.append([Decimal(trkpt.get('lat')), Decimal(trkpt.get('lon')), Decimal(ele_str)])
            fix_strs.append(trkpt.findtext('gpx:fix', namespaces=ns))
            sat_strs.append(trkpt.findtext('gpx:sat', namespaces=ns))

        # Keep optional fields only if every point has them
        if len({f is None for f in fix_strs}) > 1:
            raise ValueError("Only some <trkpt> elements have <fix>.")
        fix: Optional[list] = None if fix_strs[0] is None else [cls.FixType.from_gpx_str(f) for f in fix_strs]
        if len({s is None for s in sat_strs}) > 1:
            raise ValueError("Only some <trkpt> elements have <sat>.")
        sat: Optional[list] = None if sat_strs[0] is None else [int(s) for s in sat_strs]
        return cls(frame_id, timestamps, lat_lon_alt, altitude_reference, fix, sat)

    @classmethod
    @typechecked
    def from_gnsslogger_txt(cls, txt_path: Union[Path, str], frame_id: str, provider: str) -> 'GNSSData':
        """
        Creates a class structure from the ``Fix`` rows of a GnssLogger (Android app) ``.txt`` log whose ``Provider``
        is ``provider``, such as ``'GPS'`` for the GNSS chipset's fixes or ``'FLP'`` for Android's Fused Location
        Provider. Columns are found by name in the file's ``# Fix,...`` header line, and all other record types (raw
        measurements, IMU, etc.) are ignored. Altitudes are WGS-84 ellipsoid heights, as Android documents for
        ``Location``, and the log has no fix type or satellite count, so ``fix`` and ``sat`` are None.

        Args:
            txt_path (Path | str): Path to the GnssLogger .txt file.
            frame_id (str): The frame where this GNSS data was collected.
            provider (str): Value of the ``Provider`` column whose rows to load.
        Returns:
            GNSSData: Instance of this class.
        Raises:
            ValueError: If the file has no ``# Fix`` header line, the header lacks a needed column (as in older
                GnssLogger versions), no Fix row has ``provider``, or one of those rows is missing a needed value.

        Warning:
            This function has not been human verified yet.
        """

        # Collect the Fix header and rows, keeping line numbers for error messages
        header: Optional[List[str]] = None
        rows: List[Tuple[int, List[str]]] = []
        with open(txt_path) as f:
            for line_num, line in enumerate(f, start=1):
                fields: List[str] = line.rstrip('\n').split(',')
                if fields[0] == '# Fix':
                    header = fields
                elif fields[0] == 'Fix':
                    rows.append((line_num, fields))
        if header is None:
            raise ValueError(f"GnssLogger file {txt_path} has no '# Fix' header line.")

        # Locate the needed columns by name
        needed: List[str] = ['Provider', 'LatitudeDegrees', 'LongitudeDegrees', 'AltitudeMeters', 'UnixTimeMillis']
        missing: List[str] = [name for name in needed if name not in header]
        if missing:
            raise ValueError(f"The '# Fix' header of {txt_path} is missing columns {missing}; only GnssLogger v3 "
                             f"logs are supported.")
        col: dict = {name: header.index(name) for name in needed}

        # Keep only the requested provider's rows
        provider_rows: List[Tuple[int, List[str]]] = [(n, r) for n, r in rows if r[col['Provider']] == provider]
        if not provider_rows:
            found: List[str] = sorted({r[col['Provider']] for _, r in rows})
            raise ValueError(f"No Fix rows with provider {provider!r} in {txt_path}; found providers {found}.")

        # Extract the values, converting milliseconds to seconds exactly
        timestamps: List[Decimal] = []
        lat_lon_alt: List[List[Decimal]] = []
        for line_num, fields in provider_rows:
            for name in needed[1:]:
                if fields[col[name]] == '':
                    raise ValueError(f"Fix on line {line_num} of {txt_path} is missing {name}.")
            timestamps.append(Decimal(fields[col['UnixTimeMillis']]) / Decimal(1000))
            lat_lon_alt.append([Decimal(fields[col['LatitudeDegrees']]), Decimal(fields[col['LongitudeDegrees']]),
                                Decimal(fields[col['AltitudeMeters']])])
        return cls(frame_id, timestamps, lat_lon_alt, cls.AltitudeReference.ELLIPSOID)

    @classmethod
    @typechecked
    def from_ros2_bag(cls, bag_path: Union[Path, str], gnss_topic: str, frame_id: str,
                      external_msgs_path: Union[Path, str], altitude_reference: 'GNSSData.AltitudeReference') -> 'GNSSData':
        """
        Creates a class structure from a ROS2 bag topic of PX4 ``px4_msgs/SensorGps`` messages, timestamped by the
        receiver's ``time_utc_usec``. Messages whose ``time_utc_usec`` is 0, which PX4 sends before the receiver
        knows UTC, are skipped. Altitudes come from ``altitude_msl_m``, as some PX4 GPS drivers copy it into
        ``altitude_ellipsoid_m``, and the message does not say which geoid it uses, so the caller must provide it.

        Args:
            bag_path (Path | str): Path to the ROS2 bag.
            gnss_topic (str): Topic of the SensorGps messages.
            frame_id (str): The frame where this GNSS data was collected.
            external_msgs_path (Path | str): Directory containing ``px4_msgs/msg/SensorGps.msg``.
            altitude_reference (GNSSData.AltitudeReference): Surface that ``altitude_msl_m`` is measured from.
        Returns:
            GNSSData: Instance of this class.
        Raises:
            ValueError: If ``gnss_topic`` is not in the bag, a message has an RTK or extrapolated ``fix_type`` (which
                ``GNSSData.FixType`` cannot represent), or no message has a UTC time.

        Warning:
            This function has not been human verified yet.
        """

        # Get the typestore with the SensorGps definition, ensuring the topic exists
        bag_wrapper = Ros2BagWrapper(bag_path, external_msgs_path)
        typestore: Typestore = bag_wrapper.get_typestore()
        bag_wrapper.get_topic_count(gnss_topic)

        # Map PX4 fix types to ours; PX4 uses both 0 and 1 for no fix
        px4_to_fix: dict = {0: cls.FixType.NO_FIX, 1: cls.FixType.NO_FIX, 2: cls.FixType.TWO_D,
                            3: cls.FixType.THREE_D, 4: cls.FixType.DGPS}

        # Extract the values from each message with a UTC time, converting microseconds to seconds exactly
        timestamps: List[Decimal] = []
        lat_lon_alt: List[List[Decimal]] = []
        fix: List['GNSSData.FixType'] = []
        sat: List[int] = []
        with Reader2(bag_path) as reader:
            connections = [x for x in reader.connections if x.topic == gnss_topic]
            for conn, _, rawdata in reader.messages(connections=connections):
                msg = typestore.deserialize_cdr(rawdata, conn.msgtype)
                if msg.time_utc_usec == 0:
                    continue
                if msg.fix_type not in px4_to_fix:
                    raise ValueError(f"SensorGps fix_type {msg.fix_type} on {gnss_topic!r} is not supported; only "
                                     f"{list(px4_to_fix)} can be represented as a GNSSData.FixType.")
                timestamps.append(Decimal(msg.time_utc_usec) / Decimal(1000000))
                lat_lon_alt.append([Decimal(str(msg.latitude_deg)), Decimal(str(msg.longitude_deg)),
                                    Decimal(str(msg.altitude_msl_m))])
                fix.append(px4_to_fix[msg.fix_type])
                sat.append(msg.satellites_used)
        if not timestamps:
            raise ValueError(f"No messages on {gnss_topic!r} have a UTC time (time_utc_usec is 0 in all of them).")
        return cls(frame_id, timestamps, lat_lon_alt, altitude_reference, fix, sat)

    # TODO: Restore once tested, along with position_covariance, position_covariance_type, status, and service
    # @classmethod
    # @typechecked
    # def from_ros1_bag(cls, bag_path: Union[Path, str], gnss_topic: str):
    #     """
    #     Creates a class structure from a ROS1 bag file with a NavSatFix topic.
    #
    #     Args:
    #         bag_path (Path | str): Path to the ROS1 .bag file.
    #         gnss_topic (str): Topic of the sensor_msgs/NavSatFix messages.
    #     Returns:
    #         GNSSData: Instance of this class.
    #     Raises:
    #         ValueError: If ``gnss_topic`` is not present in the bag.
    #     """
    #
    #     typestore = get_typestore(Stores.ROS1_NOETIC)
    #
    #     with Reader1(Path(bag_path)) as reader:
    #         conns = [c for c in reader.connections if c.topic == gnss_topic]
    #         if not conns:
    #             raise ValueError(f"Topic {gnss_topic!r} not found in bag {bag_path}.")
    #         conn = conns[0]
    #
    #         num_msgs = len(reader.indexes[conn.id])
    #         timestamps_np = np.zeros(num_msgs, dtype=Decimal)
    #         lat_lon_alt_np = np.zeros((num_msgs, 3), dtype=Decimal)
    #         position_covariance_np = np.zeros((num_msgs, 3, 3), dtype=Decimal)
    #         position_covariance_type_np = np.zeros(num_msgs, dtype=np.uint8)
    #         status_np = np.zeros(num_msgs, dtype=np.int8)
    #         service_np = np.zeros(num_msgs, dtype=np.uint16)
    #
    #         frame_id = None
    #         pbar = tqdm.tqdm(total=num_msgs, desc="Extracting GNSS...", unit=" msgs")
    #
    #         for i, (_, _, rawdata) in enumerate(reader.messages(connections=conns)):
    #             msg = typestore.deserialize_ros1(rawdata, conn.msgtype)
    #
    #             if i == 0:
    #                 frame_id = msg.header.frame_id
    #
    #             timestamps_np[i] = (Decimal(msg.header.stamp.sec) +
    #                                 Decimal(msg.header.stamp.nanosec) * Decimal('1e-9'))
    #             lat_lon_alt_np[i] = np.array([Decimal(str(msg.latitude)), Decimal(str(msg.longitude)),
    #                                           Decimal(str(msg.altitude))])
    #             position_covariance_np[i] = col_to_dec_arr(np.array(msg.position_covariance)).reshape(3, 3)
    #             position_covariance_type_np[i] = msg.position_covariance_type
    #             status_np[i] = msg.status.status
    #             service_np[i] = msg.status.service
    #
    #             pbar.update(1)
    #
    #     return cls(frame_id, timestamps_np, lat_lon_alt_np, position_covariance_np,
    #                position_covariance_type_np, status_np, service_np)

    # =========================================================================
    # ============================ Export Methods =============================
    # =========================================================================

    def to_PathData(self, frame_id: str, origin_lat_lon_alt: Union[np.ndarray, list]) -> PathData:
        """
        Converts to a PathData of East-North-Up (ENU) positions in meters, centered at ``origin_lat_lon_alt``;
        GNSSData objects converted with the same origin and ``frame_id`` share a frame. Geoid-referenced altitudes
        (and the origin's, which uses the same ``altitude_reference``) are first converted to WGS-84 ellipsoid
        heights, orientations are set to identity as GNSS does not measure them, and ``fix``/``sat`` are dropped.

        Args:
            frame_id (str): Name of the new local ENU frame (e.g. ``"enu"``).
            origin_lat_lon_alt (np.ndarray | list): Latitude (deg), longitude (deg), and altitude (m, measured from
                ``altitude_reference``) of the ENU frame origin.
        Returns:
            PathData: Positions in the ENU frame, with this object's timestamps.
        Raises:
            ValueError: If this object has no points or an ``UNKNOWN`` altitude reference.
            pyproj.exceptions.ProjError: If a needed geoid grid is not cached and cannot be downloaded.
        """
        if self.len() == 0:
            raise ValueError("Cannot convert GNSSData with no points to PathData.")
        if self.altitude_reference == GNSSData.AltitudeReference.UNKNOWN:
            raise ValueError("Cannot convert GNSSData with an UNKNOWN altitude reference to PathData.")

        # Convert geoid heights to WGS-84 ellipsoid heights, which the ENU conversion requires
        lat_lon_ell: np.ndarray = self.lat_lon_alt
        origin_ell: np.ndarray = np.asarray(origin_lat_lon_alt)
        if self.altitude_reference != GNSSData.AltitudeReference.ELLIPSOID:
            geoid_epsg: int = {GNSSData.AltitudeReference.GEOID_EGM2008: 3855,
                               GNSSData.AltitudeReference.GEOID_EGM96: 5773}[self.altitude_reference]
            lat_lon_ell = geoid_to_ellipsoid_height(self.lat_lon_alt, geoid_epsg)
            origin_ell = geoid_to_ellipsoid_height(origin_ell.reshape(1, 3), geoid_epsg)[0]

        # Convert to ENU positions with identity orientations, as GNSS does not measure orientation
        ecef: np.ndarray = geodetic_to_ecef(lat_lon_ell)
        positions: np.ndarray = ecef_to_enu(ecef, origin_ell)
        orientations: np.ndarray = np.tile([0.0, 0.0, 0.0, 1.0], (self.len(), 1))
        return PathData(frame_id, self.timestamps, positions, orientations, CoordinateFrame.ENU)
