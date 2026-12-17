from contextlib import ExitStack, redirect_stdout
from decimal import Decimal
import io
import numpy as np
import os
from pathlib import Path
from robotdataprocess import CameraData, CoordinateFrame, ImageData, NoDataNearTimeException, PathData, SequentialDataLookupParams
from robotdataprocess.data_loading.ConstellationDataLoaderSLAM import ConstellationDataLoaderSLAM
from robotdataprocess.data_loading.DataLoaderSLAM import DataLoaderSLAM
from robotdataprocess.data_loading.DataParams import DataParams
from robotdataprocess.data_loading.SensorCalibration import CameraType, SensorCalibration
from scipy.spatial.transform import Rotation as R
import tempfile
from test_AirMuseumDataLoaderSLAM import float_times, lookup_params
import unittest
from unittest.mock import call, MagicMock, patch


class _ConstellationFixture(unittest.TestCase):
    """
    Every robotdataprocess reader ConstellationDataLoaderSLAM uses, mocked; ENU paths and transform math stay real.
    """

    K: np.ndarray = np.array([[418.0, 0.0, 429.5], [0.0, 417.4, 243.3], [0.0, 0.0, 1.0]])
    D: np.ndarray = np.array([-0.0578, 0.0711, 0.0002, 0.0006, -0.0227])
    WIDTH: int = 848
    HEIGHT: int = 480

    RGB_TIMES: list = [Decimal('100.6'), Decimal('100.7')]
    DEPTH_TIMES: list = [Decimal('100.65'), Decimal('100.75')]

    # GPX spans differ per robot, so cropping with the other robot's track is visible
    DOG_TIMES: list = [Decimal('100.5'), Decimal('101.0'), Decimal('103.25')]
    DRONE_TIMES: list = [Decimal(200 + i) + Decimal('0.25') for i in range(11)]

    # Per drone column: median of the first 10 fixes is 5.5, unlike the first fix (99), first 9 (5) or all 11 (5)
    DRONE_COLUMN: list = [99, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1000]
    ENU_ORIGIN: np.ndarray = np.array([5.5, 105.5, 205.5])

    # Rotation of the Go2 Kalibr result and of the inverted D435i factory TF (pose of the IMU in the optical frame)
    GO2_KALIBR_R: np.ndarray = np.array([[-0.031351, -0.999300, -0.020418],
                                         [-0.072943,  0.022661, -0.997078],
                                         [ 0.996843, -0.029770, -0.073602]])
    THUNDERSTRIKE_FACTORY_R: np.ndarray = np.array([[ 0.000400, -0.999998, -0.001784],
                                                    [-0.005058,  0.001782, -0.999986],
                                                    [ 0.999987,  0.000409, -0.005057]])

    def setUp(self) -> None:
        self.stack: ExitStack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(redirect_stdout(io.StringIO()))
        module: str = 'robotdataprocess.data_loading.ConstellationDataLoaderSLAM'
        self.cam_cls: MagicMock = self.stack.enter_context(patch(f'{module}.CameraData'))
        self.img_cls: MagicMock = self.stack.enter_context(patch(f'{module}.ImageDataOnDisk'))
        self.odom_cls: MagicMock = self.stack.enter_context(patch(f'{module}.OdometryData'))
        self.gnss_cls: MagicMock = self.stack.enter_context(patch(f'{module}.GNSSData'))

        self.cam_cls.from_ros2_bag.side_effect = self._new_camera_info
        self.cam_cls.from_K_mono.side_effect = CameraData.from_K_mono
        self.img_cls.from_ros2_bag.side_effect = self._new_bag_images
        self.odom_cls.from_ros2_bag.side_effect = self._new_bag_odom
        self.gnss_cls.from_gpx.side_effect = self._new_gpx
        self.gnss_cls.from_gnsslogger_txt.side_effect = self._new_gpx
        self.gnss_cls.from_ros2_bag.side_effect = self._new_px4_gps
        self.gnss_cls.side_effect = self._new_gnss
        self.rgb_encoding: object = ImageData.ImageEncoding.RGB8
        self.depth_encoding: object = ImageData.ImageEncoding._16UC1
        self._reset()

    def _reset(self) -> None:
        """Clears every recorded call and created mock (used between subTests)."""
        for cls_mock in [self.cam_cls, self.img_cls, self.odom_cls, self.gnss_cls]:
            cls_mock.reset_mock()
        self.images: dict = {}
        self.odoms: list = []
        self.gpx: dict = {}
        self.constructed_gnss: list = []

    def _new_camera_info(self, bag: Path, topic: str) -> MagicMock:
        """Side effect for CameraData.from_ros2_bag."""
        info: MagicMock = MagicMock()
        info.K, info.D, info.width, info.height = self.K, self.D, self.WIDTH, self.HEIGHT
        return info

    def _new_bag_images(self, bag: Path, topic: str) -> MagicMock:
        """Side effect for ImageDataOnDisk.from_ros2_bag: the RGB or depth stream, by topic."""
        img: MagicMock = MagicMock()
        img.images = ['img0', 'img1']
        if 'depth' not in topic:
            img.timestamps, img.encoding = self.RGB_TIMES, self.rgb_encoding
        else:
            img.timestamps, img.encoding = self.DEPTH_TIMES, self.depth_encoding
        self.images[topic] = img
        return img

    def _new_bag_odom(self, bag: Path, topic: str, frame: CoordinateFrame, correct_clock: bool = False) -> MagicMock:
        """Side effect for OdometryData.from_ros2_bag: the k-th trajectory has timestamps (10k + 0.5, 10k + 0.75)."""
        base: int = 10 * (len(self.odoms) + 1)
        odom: MagicMock = MagicMock()
        odom.timestamps = [Decimal(f'{base}.5'), Decimal(f'{base}.75')]
        odom.positions = np.full((2, 3), float(len(self.odoms) + 1))
        odom.orientations = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]
        self.odoms.append(odom)
        return odom

    def _new_gpx(self, path: Path, frame_id: str, altitude_reference_or_provider: object) -> MagicMock:
        """Side effect for GNSSData.from_gpx and from_gnsslogger_txt: the dog or drone track, by frame_id, recorded
        by file name."""
        if frame_id == 'Go2':
            times: list = self.DOG_TIMES
            lat_lon_alt: list = [[Decimal(30 + i), Decimal(130 + i), Decimal(230 + i)] for i in range(len(times))]
        else:
            times = self.DRONE_TIMES
            lat_lon_alt = [[Decimal(c), Decimal(c + 100), Decimal(c + 200)] for c in self.DRONE_COLUMN]
        gnss: MagicMock = self._gnss_track(times, lat_lon_alt)
        self.gpx.setdefault(path.name, []).append(gnss)
        return gnss

    def _new_px4_gps(self, bag: Path, topic: str, frame_id: str, msgs_path: Path,
                     altitude_reference: object) -> MagicMock:
        """Side effect for GNSSData.from_ros2_bag: three drone fixes whose PX4 altitude (999 m) must be replaced."""
        times: list = [Decimal('198.0'), Decimal('200.125'), Decimal('201.25')]
        gps: MagicMock = self._gnss_track(times, [[Decimal(c), Decimal(c + 100), Decimal(999)] for c in (1, 2, 3)])
        gps.fix, gps.sat = ['fix0', 'fix1', 'fix2'], [14, 15, 16]
        return gps

    def _new_gnss(self, frame_id: str, timestamps: object, lat_lon_alt: object, altitude_reference: object,
                  fix: object, sat: object) -> MagicMock:
        """Side effect for the GNSSData constructor: a track of the given fixes, recorded."""
        gnss: MagicMock = self._gnss_track(list(timestamps), np.asarray(lat_lon_alt).tolist())
        self.constructed_gnss.append(gnss)
        return gnss

    @staticmethod
    def _gnss_track(times: list, lat_lon_alt: list) -> MagicMock:
        """A GNSSData mock with the given fixes, whose real ENU path has one distinct position per fix and identity
        orientations."""
        gnss: MagicMock = MagicMock()
        gnss.timestamps = np.array(times, dtype=object)
        gnss.lat_lon_alt = np.array(lat_lon_alt, dtype=object)
        enu_path: PathData = PathData('enu', gnss.timestamps, np.arange(3 * len(times), dtype=np.float64).reshape(-1, 3),
                                      np.tile([0.0, 0.0, 0.0, 1.0], (len(times), 1)), CoordinateFrame.ENU)
        gnss.to_PathData.return_value = enu_path
        return gnss

    def _load(self, robots: list, use_lidar: bool = False, use_gt_odom: bool = False, skip_images: bool = False,
              skip_odom: bool = False, skip_ground_truth: bool = False) -> tuple:
        """Calls load_data with explicit flags."""
        return ConstellationDataLoaderSLAM.load_data("/tt", robots, use_lidar, use_gt_odom, skip_images, skip_odom,
                                                     skip_ground_truth)

    def _assert_no_stream_reads(self) -> None:
        """Asserts no image or odometry stream was read."""
        self.img_cls.from_ros2_bag.assert_not_called()
        self.odom_cls.from_ros2_bag.assert_not_called()

    def _assert_cropped(self, stream: MagicMock, start: str, end: str) -> None:
        """Asserts a stream was cropped exactly once, to [start, end]."""
        stream.crop_data.assert_called_once_with(Decimal(start), Decimal(end))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestConstellationCalibration(_ConstellationFixture):
    """get_calibration: camera model from camera_info, extrinsics composed from the measured constants."""

    def test_camera_model_from_rgb_camera_info(self) -> None:
        calibration: SensorCalibration = ConstellationDataLoaderSLAM.get_calibration("/tt", "Go2")
        self.assertEqual(self.cam_cls.from_ros2_bag.mock_calls, [call(Path('/tt/data/Go2'), '/Go2/camera_info')])
        rgb_params = calibration.get_cam_params(CameraType.RGB)
        np.testing.assert_array_equal(rgb_params.K, self.K)
        np.testing.assert_array_equal(rgb_params.D, self.D)
        self.assertEqual((rgb_params.width, rgb_params.height), (self.WIDTH, self.HEIGHT))

        # Depth is aligned to colour, so it shares the RGB model; no LiDAR
        self.assertIsNone(calibration._depth_camera)
        self.assertIs(calibration.get_cam_params(CameraType.DEPTH), rgb_params)
        self.assertIsNone(calibration.T_base_lidar)
        self._assert_no_stream_reads()
        self.gnss_cls.from_gpx.assert_not_called()

    def test_go2_extrinsics(self) -> None:
        calibration: SensorCalibration = ConstellationDataLoaderSLAM.get_calibration("/tt", "Go2")

        # Camera in base_link: Kalibr inverted, then the URDF IMU offset (385 mm ahead, 12 mm right, 89 mm up)
        np.testing.assert_allclose(calibration.T_O_to_OPT[:3, :3], self.GO2_KALIBR_R.T, atol=1e-5)
        np.testing.assert_allclose(calibration.T_O_to_OPT[:3, 3], [0.385173, -0.011536, 0.088651], atol=1e-6)

        # GT frame keeps base_link's axes and sits at the antenna, 1 in along +y and 14 in along -z of the camera
        np.testing.assert_allclose(calibration.T_OPT_to_FLU[:3, :3], self.GO2_KALIBR_R, atol=1e-5)
        np.testing.assert_allclose(calibration.T_OPT_to_FLU[:3, 3], [0.0, 0.0254, -0.3556], atol=1e-9)
        np.testing.assert_allclose(calibration.T_OPT_to_FLU[3], [0.0, 0.0, 0.0, 1.0])

    def test_thunderstrike_extrinsics(self) -> None:
        calibration: SensorCalibration = ConstellationDataLoaderSLAM.get_calibration("/tt", "Thunderstrike")

        # Colour optical frame in camera0_link: the factory TF inverted, 14.8 mm along +y
        np.testing.assert_allclose(calibration.T_O_to_OPT[:3, :3], self.THUNDERSTRIKE_FACTORY_R.T, atol=1e-5)
        np.testing.assert_allclose(calibration.T_O_to_OPT[:3, 3], [-0.000195, 0.014824, 0.000121], atol=1e-6)

        # GT frame in camera0_link: pitched 18.6 deg up (x tilts toward +z), 1 ft back and 3.5 ft down along its own axes
        T_O_to_FLU: np.ndarray = calibration.T_O_to_OPT @ calibration.T_OPT_to_FLU
        c, s = 0.9477684100095857, 0.31895930929807
        np.testing.assert_allclose(T_O_to_FLU[:3, :3], [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], atol=1e-9)
        np.testing.assert_allclose(T_O_to_FLU[:3, :3].T @ T_O_to_FLU[:3, 3], [-0.3048, 0.0, -1.0668], atol=1e-9)

    def test_unknown_robot_raises_before_reading(self) -> None:
        calls: dict = {
            'get_calibration': lambda r: ConstellationDataLoaderSLAM.get_calibration("/tt", r),
            'get_gt_pose': lambda r: ConstellationDataLoaderSLAM.get_gt_pose("/tt", r),
            'load_sensor_streams': lambda r: ConstellationDataLoaderSLAM.load_sensor_streams("/tt", r, False, False),
            'load_data': lambda r: self._load([r]),
        }
        for name, fn in calls.items():
            for robot in ("go2", "Drone1", "", "Jackal", "Go2_Run", "Go2_run0", "Go2Run0", "Go2_Run0_",
                          "Go2_Run-1", "Go2_Run0x", "Go2_Thunderstrike", "Thunderstrike_Run"):
                with self.subTest(method=name, robot=robot):
                    self._reset()
                    with self.assertRaisesRegex(ValueError, "Unknown Constellation robot"):
                        fn(robot)
                    self._assert_no_stream_reads()
                    self.cam_cls.from_ros2_bag.assert_not_called()
                    self.gnss_cls.from_gpx.assert_not_called()


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestConstellationGroundTruth(_ConstellationFixture):
    """get_gt_pose: each robot's GPX track in one ENU frame, centred at the median of the drone's first 10 fixes."""

    def test_go2_gt_pose(self) -> None:
        gt = ConstellationDataLoaderSLAM.get_gt_pose("/tt", "Go2")
        geoid: object = self.gnss_cls.AltitudeReference.GEOID_EGM2008
        self.assertEqual(self.gnss_cls.from_gpx.mock_calls,
                         [call(Path('/tt/data/Go2.gpx'), 'Go2', geoid),
                          call(Path('/tt/data/Thunderstrike.gpx'), 'Thunderstrike', geoid)])

        # The dog's own track, converted with the shared origin
        dog = self.gpx['Go2.gpx'][0]
        dog.to_PathData.assert_called_once()
        self.assertEqual(dog.to_PathData.call_args.args[0], 'enu')
        np.testing.assert_array_equal(dog.to_PathData.call_args.args[1], self.ENU_ORIGIN)
        self.assertIs(gt, dog.to_PathData.return_value)
        np.testing.assert_array_equal(float_times(gt), np.array([100.5, 101.0, 103.25]))
        self.assertEqual(gt.get_lookup_params(), SequentialDataLookupParams(interp=True, time_tol=20.0))
        self._assert_no_stream_reads()
        self.cam_cls.from_ros2_bag.assert_not_called()

    def test_gt_pose_interpolates_across_long_gpx_gaps(self) -> None:
        # Real tracks have gaps up to 16 s; lookups just after a fix need the next fix within tolerance too
        self.DOG_TIMES = [Decimal('100.0'), Decimal('116.0'), Decimal('117.0')]
        gt = ConstellationDataLoaderSLAM.get_gt_pose("/tt", "Go2")
        gt.pose(100.01)
        np.testing.assert_allclose(gt.position(108.0), [1.5, 2.5, 3.5])

        # A gap beyond the tolerance still has no ground truth in its middle
        self._reset()
        self.DOG_TIMES = [Decimal('100.0'), Decimal('125.0'), Decimal('126.0')]
        gt = ConstellationDataLoaderSLAM.get_gt_pose("/tt", "Go2")
        with self.assertRaises(NoDataNearTimeException):
            gt.pose(100.01)

    def test_thunderstrike_gt_pose_shares_origin(self) -> None:
        gt = ConstellationDataLoaderSLAM.get_gt_pose("/tt", "Thunderstrike")
        self.assertEqual(len(self.gpx['Thunderstrike.gpx']), 1)
        np.testing.assert_array_equal(self.gpx['Thunderstrike.gpx'][0].to_PathData.call_args.args[1],
                                      self.ENU_ORIGIN)
        np.testing.assert_array_equal(float_times(gt), np.array([float(t) for t in self.DRONE_TIMES]))
        self.assertNotIn('Go2.gpx', self.gpx)

    def test_v1_2_go2_gt_pose_from_gnss_log(self) -> None:
        # V1.2 Go2 has a GnssLogger log instead of a GPX track, and no Thunderstrike track for the origin yet
        gt = ConstellationDataLoaderSLAM.get_gt_pose("/tt/V1.2", "Go2")
        log: Path = Path('/tt/V1.2/data/go2_gnss_log_2026_12_03_12_06_47.txt')
        self.gnss_cls.from_gnsslogger_txt.assert_called_once_with(log, 'Go2', 'GPS')
        self.gnss_cls.from_gpx.assert_not_called()

        # Converted about the median of Go2's own first fixes
        np.testing.assert_array_equal(self.gpx[log.name][0].to_PathData.call_args.args[1],
                                      np.array([31.0, 131.0, 231.0]))
        np.testing.assert_array_equal(float_times(gt), np.array([100.5, 101.0, 103.25]))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestConstellationLoadGnssAndOrigin(_ConstellationFixture):
    """_load_gnss_and_origin: the requested tracks in order and the shared origin, loading every track once."""

    def test_tracks_in_order_and_origin_each_loaded_once(self) -> None:
        for robots in (["Go2"], ["Thunderstrike", "Go2"], []):
            with self.subTest(robots=robots):
                self._reset()
                tracks, origin = ConstellationDataLoaderSLAM._load_gnss_and_origin("/tt", robots)

                # The origin robot's track is loaded even when not requested, and no track twice
                self.assertEqual(sorted(self.gpx.keys()), sorted({'Thunderstrike.gpx', *[r + '.gpx' for r in robots]}))
                for loaded in self.gpx.values():
                    self.assertEqual(len(loaded), 1)
                self.assertEqual(tracks, [self.gpx[r + '.gpx'][0] for r in robots])
                np.testing.assert_array_equal(origin, [5.5, 105.5, 205.5])


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestConstellationSensorStreams(_ConstellationFixture):
    """load_sensor_streams: topics, the GPX-span crop, the gravity correction, and its flags."""

    def test_go2_streams(self) -> None:
        rgb, depth, lidar, odom = ConstellationDataLoaderSLAM.load_sensor_streams("/tt", "Go2", False, False)
        bag: Path = Path('/tt/data/Go2')
        self.assertEqual(self.img_cls.from_ros2_bag.mock_calls, [call(bag, '/Go2/rgb'), call(bag, '/Go2/depth')])
        self.odom_cls.from_ros2_bag.assert_called_once_with(bag, '/Go2/odom', CoordinateFrame.FLU, correct_clock=False)
        self.assertIs(rgb, self.images['/Go2/rgb'])
        self.assertIs(depth, self.images['/Go2/depth'])
        self.assertIsNone(lidar)
        self.assertIs(odom, self.odoms[0])

        # Every stream cropped to the dog's GPX span; RGB keeps its on-disk encoding; Go2 needs no gravity fix
        for stream in (rgb, depth, odom):
            self._assert_cropped(stream, '100.5', '103.25')
        rgb.to_encoding.assert_not_called()
        odom.apply_transformation_left_side.assert_not_called()
        self.cam_cls.from_ros2_bag.assert_not_called()

    def test_thunderstrike_streams_gravity_aligned_then_cropped(self) -> None:
        rgb, depth, _, odom = ConstellationDataLoaderSLAM.load_sensor_streams("/tt", "Thunderstrike", False, False)
        bag: Path = Path('/tt/data/Thunderstrike')
        self.assertEqual(self.img_cls.from_ros2_bag.mock_calls,
                         [call(bag, '/Thunderstrike/rgb'), call(bag, '/Thunderstrike/depth')])
        self.odom_cls.from_ros2_bag.assert_called_once_with(bag, '/Thunderstrike/odom', CoordinateFrame.FLU,
                                                            correct_clock=False)
        for stream in (rgb, depth, odom):
            self._assert_cropped(stream, '200.25', '210.25')

        # The world rotation takes the measured up onto +z by the smallest (53.5 deg, horizontal-axis) rotation
        odom.apply_transformation_left_side.assert_called_once()
        T_GW_to_W: np.ndarray = odom.apply_transformation_left_side.call_args.args[0]
        up: np.ndarray = np.array([0.4864, 0.6402, 0.5946])
        np.testing.assert_allclose(T_GW_to_W[:3, :3] @ (up / np.linalg.norm(up)), [0.0, 0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(T_GW_to_W[:3, 3], np.zeros(3))
        np.testing.assert_allclose(T_GW_to_W[3], [0.0, 0.0, 0.0, 1.0])
        self.assertAlmostEqual(np.degrees(np.arccos((np.trace(T_GW_to_W[:3, :3]) - 1) / 2)), 53.51566927, places=6)
        self.assertAlmostEqual(T_GW_to_W[2, 2], up[2] / np.linalg.norm(up), places=12)

        # Rotated before cropping, both on the same odometry
        names: list = [c[0] for c in odom.mock_calls]
        self.assertLess(names.index('apply_transformation_left_side'), names.index('crop_data'))

    def test_thunderstrike_v1_1_reads_results_odometry(self) -> None:
        _, _, _, odom = ConstellationDataLoaderSLAM.load_sensor_streams("/tt/V1.1", "Thunderstrike", False, False)
        self.odom_cls.from_ros2_bag.assert_not_called()
        self.odom_cls.from_tum.assert_called_once_with(
            Path('/tt/V1.1/results/DepthICP/Thunderstrike/V1.1.txt'), 'Thunderstrike/odom', 'Thunderstrike/DepthICP',
            CoordinateFrame.FLU)
        self.assertIs(odom, self.odom_cls.from_tum.return_value)

        # Colour optical poses moved to camera0_link: the factory TF itself (IMU in optical), no gravity rotation
        odom.apply_transformation_right_side.assert_called_once()
        T_OPT_to_O: np.ndarray = odom.apply_transformation_right_side.call_args.args[0]
        np.testing.assert_allclose(T_OPT_to_O[:3, :3], self.THUNDERSTRIKE_FACTORY_R, atol=1e-9)
        np.testing.assert_allclose(T_OPT_to_O[:3, 3], [0.014824, 0.000094, 0.000190], atol=1e-9)
        np.testing.assert_allclose(T_OPT_to_O[3], [0.0, 0.0, 0.0, 1.0])
        odom.apply_transformation_left_side.assert_not_called()

        # Moved before cropping to the drone's GPX span
        self._assert_cropped(odom, '200.25', '210.25')
        names: list = [c[0] for c in odom.mock_calls]
        self.assertLess(names.index('apply_transformation_right_side'), names.index('crop_data'))

    def test_v1_2_go2_cropped_to_gnss_log(self) -> None:
        rgb, depth, _, odom = ConstellationDataLoaderSLAM.load_sensor_streams("/tt/V1.2", "Go2", False, False)
        self.gnss_cls.from_gnsslogger_txt.assert_called_once_with(
            Path('/tt/V1.2/data/go2_gnss_log_2026_12_03_12_06_47.txt'), 'Go2', 'GPS')
        self.gnss_cls.from_gpx.assert_not_called()
        for stream in (rgb, depth, odom):
            self._assert_cropped(stream, '100.5', '103.25')

    def test_go2_v1_1_still_reads_bag_odometry(self) -> None:
        _, _, _, odom = ConstellationDataLoaderSLAM.load_sensor_streams("/tt/V1.1", "Go2", False, False)
        self.odom_cls.from_ros2_bag.assert_called_once_with(Path('/tt/V1.1/data/Go2'), '/Go2/odom',
                                                            CoordinateFrame.FLU, correct_clock=False)
        self.odom_cls.from_tum.assert_not_called()
        self.assertIs(odom, self.odoms[0])

    def test_gravity_rotation_literal(self) -> None:
        with patch.dict(ConstellationDataLoaderSLAM.ODOM_WORLD_UP, {"Thunderstrike": np.array([0.0, 2.0, 0.0])}):
            T_GW_to_W: np.ndarray = ConstellationDataLoaderSLAM._T_GW_to_W("/tt", "Thunderstrike")
        np.testing.assert_allclose(T_GW_to_W, [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], atol=1e-12)
        self.assertIsNone(ConstellationDataLoaderSLAM._T_GW_to_W("/tt", "Go2"))
        self.assertIsNone(ConstellationDataLoaderSLAM._T_GW_to_W("/tt/V1.3", "Go2"))

    def test_encoding_asserts(self) -> None:
        for attr, value in (('rgb_encoding', ImageData.ImageEncoding.BGR8),
                            ('depth_encoding', ImageData.ImageEncoding._32FC1)):
            with self.subTest(case=attr):
                self._reset()
                self.rgb_encoding, self.depth_encoding = ImageData.ImageEncoding.RGB8, ImageData.ImageEncoding._16UC1
                setattr(self, attr, value)
                with self.assertRaises(AssertionError):
                    ConstellationDataLoaderSLAM.load_sensor_streams("/tt", "Go2", False, False)

    def test_skip_images(self) -> None:
        rgb, depth, _, odom = ConstellationDataLoaderSLAM.load_sensor_streams("/tt", "Go2", False, False,
                                                                              skip_images=True)
        self.assertEqual((rgb, depth), (None, None))
        self.img_cls.from_ros2_bag.assert_not_called()
        self.assertIs(odom, self.odoms[0])
        self._assert_cropped(odom, '100.5', '103.25')

    def test_skip_odom(self) -> None:
        rgb, _, _, odom = ConstellationDataLoaderSLAM.load_sensor_streams("/tt", "Thunderstrike", False, False,
                                                                          skip_odom=True)
        self.assertIsNone(odom)
        self.odom_cls.from_ros2_bag.assert_not_called()
        self._assert_cropped(rgb, '200.25', '210.25')

    def test_lidar_and_gt_odom_raise_before_reading(self) -> None:
        for use_lidar, use_gt_odom, pattern in ((True, False, "LiDAR"), (False, True, "orientation"),
                                                (True, True, "LiDAR")):
            with self.subTest(use_lidar=use_lidar, use_gt_odom=use_gt_odom):
                self._reset()
                with self.assertRaisesRegex(NotImplementedError, pattern):
                    ConstellationDataLoaderSLAM.load_sensor_streams("/tt", "Go2", use_lidar, use_gt_odom)
                self._assert_no_stream_reads()
                self.gnss_cls.from_gpx.assert_not_called()


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestConstellationV1_3(_ConstellationFixture):
    """V1.3: Go2's new GnssLogger log and antenna mount, and Thunderstrike's bag GPS with rangefinder heights, Here3+
    mount, 20 deg camera pitch, in-flight gravity correction and post-takeoff crop."""

    def setUp(self) -> None:
        super().setUp()
        tmp_dir: tempfile.TemporaryDirectory = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self.dataset: Path = Path(tmp_dir.name) / 'V1.3'
        (self.dataset / 'data').mkdir(parents=True)
        (self.dataset / 'results' / 'robotdataprocess').mkdir(parents=True)

        # Rangefinder heights: resting (0.0998) before 199 s, 1 m higher at 201.25 s, resting again at 300 s
        (self.dataset / 'results' / 'robotdataprocess' / 'Thunderstrike_height_above_ground.csv').write_text(
            'utc_s,height_above_ground_m\n199.0,0.0998\n201.25,1.0998\n300.0,0.0998\n')

    def test_thunderstrike_gt_from_bag_gps_with_rangefinder_altitude(self) -> None:
        gt = ConstellationDataLoaderSLAM.get_gt_pose(str(self.dataset), "Thunderstrike")
        self.gnss_cls.from_gpx.assert_not_called()
        self.gnss_cls.from_ros2_bag.assert_called_once_with(
            self.dataset / 'data' / 'Thunderstrike', '/Thunderstrike/gps', 'Thunderstrike',
            self.dataset / 'data' / 'msgs', self.gnss_cls.AltitudeReference.UNKNOWN)

        # Rebuilt with ellipsoid altitudes: 248.53 m ground + 0.2050 m antenna above the rangefinder's zero + the
        # rangefinder height, held at its first reading before the CSV starts; lat/lon, fix and sat kept
        args: tuple = self.gnss_cls.call_args.args
        self.assertEqual(args[0], 'Thunderstrike')
        self.assertEqual(list(args[1]), [Decimal('198.0'), Decimal('200.125'), Decimal('201.25')])
        np.testing.assert_allclose(np.asarray(args[2], dtype=np.float64),
                                   [[1.0, 101.0, 248.8348], [2.0, 102.0, 249.3348], [3.0, 103.0, 249.8348]],
                                   atol=1e-9)
        self.assertIs(args[3], self.gnss_cls.AltitudeReference.ELLIPSOID)
        self.assertEqual((args[4], args[5]), (['fix0', 'fix1', 'fix2'], [14, 15, 16]))

        # Converted about the median of its own rebuilt first fixes
        self.assertEqual(len(self.constructed_gnss), 1)
        np.testing.assert_allclose(self.constructed_gnss[0].to_PathData.call_args.args[1], [2.0, 102.0, 249.3348],
                                   atol=1e-9)
        np.testing.assert_array_equal(float_times(gt), np.array([198.0, 200.125, 201.25]))

    def test_go2_gt_from_new_gnss_log_about_thunderstrike_origin(self) -> None:
        ConstellationDataLoaderSLAM.get_gt_pose(str(self.dataset), "Go2")
        log: Path = self.dataset / 'data' / 'go2_gnss_log_2026_12_03_15_35_39.txt'
        self.gnss_cls.from_gnsslogger_txt.assert_called_once_with(log, 'Go2', 'GPS')
        self.gnss_cls.from_gpx.assert_not_called()
        dog = self.gpx[log.name][0]
        np.testing.assert_allclose(dog.to_PathData.call_args.args[1], [2.0, 102.0, 249.3348], atol=1e-9)

    def test_thunderstrike_streams_gravity_aligned_then_cropped_after_takeoff(self) -> None:
        rgb, depth, _, odom = ConstellationDataLoaderSLAM.load_sensor_streams(str(self.dataset), "Thunderstrike",
                                                                              False, False)
        self.odom_cls.from_ros2_bag.assert_called_once_with(self.dataset / 'data' / 'Thunderstrike',
                                                            '/Thunderstrike/odom', CoordinateFrame.FLU,
                                                            correct_clock=False)

        # 15 s after takeoff, once the odometry's gravity has settled, to landing
        for stream in (rgb, depth, odom):
            self._assert_cropped(stream, '1796327906.3', '1796328177.0')

        # The world rotation takes PX4's in-flight up onto +z, about 18.2 deg
        T_GW_to_W: np.ndarray = odom.apply_transformation_left_side.call_args.args[0]
        up: np.ndarray = np.array([0.3105, 0.0406, 0.9497])
        np.testing.assert_allclose(T_GW_to_W[:3, :3] @ (up / np.linalg.norm(up)), [0.0, 0.0, 1.0], atol=1e-12)
        self.assertAlmostEqual(np.degrees(np.arccos((np.trace(T_GW_to_W[:3, :3]) - 1) / 2)), 18.2, places=1)
        names: list = [c[0] for c in odom.mock_calls]
        self.assertLess(names.index('apply_transformation_left_side'), names.index('crop_data'))

    def test_go2_streams_cropped_to_new_gnss_log(self) -> None:
        rgb, depth, _, odom = ConstellationDataLoaderSLAM.load_sensor_streams(str(self.dataset), "Go2", False, False)
        self.gnss_cls.from_gnsslogger_txt.assert_called_once_with(
            self.dataset / 'data' / 'go2_gnss_log_2026_12_03_15_35_39.txt', 'Go2', 'GPS')
        for stream in (rgb, depth, odom):
            self._assert_cropped(stream, '100.5', '103.25')
        odom.apply_transformation_left_side.assert_not_called()

    def test_thunderstrike_extrinsics(self) -> None:
        calibration: SensorCalibration = ConstellationDataLoaderSLAM.get_calibration(str(self.dataset), "Thunderstrike")

        # GT frame in camera0_link: pitched 20 deg up; the Here3+ 0.2 m behind and 0.18 m above the camera along it
        T_O_to_FLU: np.ndarray = calibration.T_O_to_OPT @ calibration.T_OPT_to_FLU
        c, s = 0.9396926207859084, 0.3420201433256687
        np.testing.assert_allclose(T_O_to_FLU[:3, :3], [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], atol=1e-9)
        camera_to_antenna: np.ndarray = T_O_to_FLU[:3, 3] - calibration.T_O_to_OPT[:3, 3]
        np.testing.assert_allclose(T_O_to_FLU[:3, :3].T @ camera_to_antenna, [-0.2, 0.0, 0.18], atol=1e-9)

    def test_go2_extrinsics(self) -> None:
        # The antenna moved 1.5 in up (-y in the optical frame): 0.5 in along -y and 14 in along -z of the camera
        calibration: SensorCalibration = ConstellationDataLoaderSLAM.get_calibration(str(self.dataset), "Go2")
        np.testing.assert_allclose(calibration.T_OPT_to_FLU[:3, 3], [0.0, -0.0127, -0.3556], atol=1e-9)
        np.testing.assert_allclose(calibration.T_OPT_to_FLU[:3, :3], self.GO2_KALIBR_R, atol=1e-5)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestConstellationLoadData(_ConstellationFixture):
    """load_data: calibration, streams and ground truth packaged into DataParams per robot."""

    def test_go2(self) -> None:
        robot_data, gt = self._load(["Go2"])
        params: DataParams = robot_data["Go2"]

        # RGB converted to BGR8 (depth untouched), both streams with the RGB camera model and Go2's time tolerance
        self.images['/Go2/rgb'].to_encoding.assert_called_once_with(ImageData.ImageEncoding.BGR8)
        self.images['/Go2/depth'].to_encoding.assert_not_called()
        self.assertIs(params._img_data, self.images['/Go2/rgb'])
        self.assertIs(params._depth_data, self.images['/Go2/depth'])
        for img_data, times in ((params._img_data, [100.6, 100.7]), (params._depth_data, [100.65, 100.75])):
            np.testing.assert_array_equal(float_times(img_data), np.array(times))
            self.assertEqual(lookup_params(img_data), SequentialDataLookupParams(time_tol=0.05))
            self.assertEqual(img_data.images, ['img0', 'img1'])
        for camera in (CameraType.RGB, CameraType.DEPTH):
            np.testing.assert_array_equal(np.array(params.calibration.get_cam_params(camera).K).reshape((3, 3)), self.K)
            np.testing.assert_array_equal(params.calibration.get_cam_params(camera).D, self.D)

        # Odometry, which mapping post-multiplies by the calibration's T_O_to_OPT into camera poses
        pose = params._pose_data
        self.assertIs(pose, self.odoms[0])
        np.testing.assert_array_equal(float_times(pose), np.array([10.5, 10.75]))
        self.assertIsNotNone(params.calibration.T_O_to_OPT)
        self.assertEqual(lookup_params(pose), SequentialDataLookupParams(interp=True, time_tol=10.0))

        # Ground truth and DataParams
        self.assertEqual(list(gt.keys()), ["Go2"])
        np.testing.assert_array_equal(float_times(gt["Go2"]), np.array([100.5, 101.0, 103.25]))
        np.testing.assert_allclose(params.calibration.T_OPT_to_FLU[:3, 3], [0.0, 0.0254, -0.3556], atol=1e-9)
        self.assertEqual(params.dt, 1 / 6)
        self.assertIsNone(params._lidar_data)

    def test_thunderstrike_time_tolerance(self) -> None:
        robot_data, _ = self._load(["Thunderstrike"])
        self.assertEqual(lookup_params(robot_data["Thunderstrike"]._img_data).time_tol, 0.1)
        self.assertEqual(lookup_params(robot_data["Thunderstrike"]._depth_data).time_tol, 0.1)

    def test_skip_ground_truth_still_crops_to_gpx(self) -> None:
        robot_data, gt = self._load(["Go2"], skip_ground_truth=True)
        self.assertEqual(gt, {})
        for gnss in self.gpx['Go2.gpx']:
            gnss.to_PathData.assert_not_called()
        self._assert_cropped(self.odoms[0], '100.5', '103.25')
        self.assertIsNotNone(robot_data["Go2"]._pose_data)

    def test_skip_images(self) -> None:
        robot_data, gt = self._load(["Go2"], skip_images=True)
        self.img_cls.from_ros2_bag.assert_not_called()
        self.assertIsNone(robot_data["Go2"]._img_data)
        self.assertIsNone(robot_data["Go2"]._depth_data)
        self.assertIsNotNone(robot_data["Go2"]._pose_data)
        self.cam_cls.from_ros2_bag.assert_called_once()
        self.assertIn("Go2", gt)

    def test_skip_odom(self) -> None:
        robot_data, gt = self._load(["Go2"], skip_odom=True)
        self.odom_cls.from_ros2_bag.assert_not_called()
        self.assertIsNone(robot_data["Go2"]._pose_data)
        self.assertIsNotNone(robot_data["Go2"]._img_data)
        self.assertIn("Go2", gt)

    def test_lidar_and_gt_odom_raise(self) -> None:
        for kwargs, pattern in ((dict(use_lidar=True), "LiDAR"), (dict(use_gt_odom=True), "orientation")):
            with self.subTest(**kwargs):
                self._reset()
                with self.assertRaisesRegex(NotImplementedError, pattern):
                    self._load(["Go2"], **kwargs)
                self._assert_no_stream_reads()

    def test_multiple_robots_order_and_empty(self) -> None:
        robot_data, gt = self._load(["Thunderstrike", "Go2"])
        self.assertEqual(list(robot_data.keys()), ["Thunderstrike", "Go2"])
        self.assertEqual(list(gt.keys()), ["Thunderstrike", "Go2"])
        np.testing.assert_array_equal(float_times(robot_data["Go2"]._pose_data), np.array([20.5, 20.75]))
        self.odoms[0].apply_transformation_left_side.assert_called_once()
        self.odoms[1].apply_transformation_left_side.assert_not_called()

        self._reset()
        self.assertEqual(self._load([]), ({}, {}))
        self._assert_no_stream_reads()
        self.gnss_cls.from_gpx.assert_not_called()


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestConstellationV1_4(_ConstellationFixture):
    """V1.4 on: bags recorded by constellation-nexus, with each robot's own topic names, the Go2 body's odometry moved
    onto the Orin's clock, cuVSLAM's levelled drone odometry, no cropping, and VICON ground truth (not yet read)."""

    dataset: str = '/d/V1.4'

    def test_go2_streams_from_its_own_topics_with_its_body_clock_corrected(self) -> None:
        rgb, depth, _, odom = ConstellationDataLoaderSLAM.load_sensor_streams(self.dataset, "Go2", False, False)
        bag: Path = Path('/d/V1.4/data/Go2')
        self.assertEqual([call(bag, '/Go2/rgb'), call(bag, '/Go2/depth')], self.img_cls.from_ros2_bag.mock_calls)
        self.odom_cls.from_ros2_bag.assert_called_once_with(bag, '/utlidar/robot_odom', CoordinateFrame.FLU,
                                                            correct_clock=True)
        # Uncropped, and no gravity rotation
        for stream in (rgb, depth, odom):
            stream.crop_data.assert_not_called()
        odom.apply_transformation_left_side.assert_not_called()
        self.gnss_cls.from_gpx.assert_not_called()

    def test_thunderstrike_streams_from_its_camera_and_cuvslam(self) -> None:
        rgb, depth, _, odom = ConstellationDataLoaderSLAM.load_sensor_streams(self.dataset, "Thunderstrike", False, False)
        bag: Path = Path('/d/V1.4/data/Thunderstrike')
        self.assertEqual([call(bag, '/camera0/color/image_raw'), call(bag, '/camera0/aligned_depth_to_color/image_raw')],
                         self.img_cls.from_ros2_bag.mock_calls)
        # cuVSLAM's odometry is stamped by the drone's own (synced) clock, and already levelled
        self.odom_cls.from_ros2_bag.assert_called_once_with(bag, '/visual_slam/tracking/odometry_level',
                                                            CoordinateFrame.FLU, correct_clock=False)
        for stream in (rgb, depth, odom):
            stream.crop_data.assert_not_called()
        odom.apply_transformation_left_side.assert_not_called()

    def test_each_robots_camera_info(self) -> None:
        for robot, topic in [("Go2", '/Go2/camera_info'), ("Thunderstrike", '/camera0/color/camera_info')]:
            with self.subTest(robot=robot):
                self._reset()
                ConstellationDataLoaderSLAM.get_calibration(self.dataset, robot)
                self.cam_cls.from_ros2_bag.assert_called_once_with(Path(f'/d/V1.4/data/{robot}'), topic)

    def test_ground_truth_is_not_read_yet(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, r"^Constellation V1\.4 ground truth comes from VICON, which "
                                                         r"is not read yet; load with skip_ground_truth\.$"):
            ConstellationDataLoaderSLAM.get_gt_pose(self.dataset, "Go2")
        self.gnss_cls.from_gpx.assert_not_called()

    def test_loading_without_ground_truth_pairs_images_by_each_robots_rate(self) -> None:
        data, gt = ConstellationDataLoaderSLAM.load_data(self.dataset, ["Go2", "Thunderstrike"], False, False,
                                                         skip_ground_truth=True)
        self.assertEqual({}, gt)
        # The drone's camera now runs at about 15 Hz, as the Go2's does
        for robot, tol in [("Go2", 0.05), ("Thunderstrike", 0.033)]:
            with self.subTest(robot=robot):
                params = data[robot]._img_data.set_lookup_params.call_args.args[0]
                self.assertEqual(tol, params.time_tol)

    def test_which_versions_are_recorded_by_constellation_nexus(self) -> None:
        for name, nexus in [('V1.4', True), ('V1.10', True), ('V2.0', True), ('V1.3', False), ('V1.0', False),
                            ('V0.9', False), ('tt', False), ('V1', False), ('V1.4b', False)]:
            with self.subTest(name=name):
                self.assertEqual(nexus, ConstellationDataLoaderSLAM._recorded_by_nexus(f'/d/{name}'))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestConstellationRuns(_ConstellationFixture):
    """Several recordings of one robot in a version, in folders named <Robot>_Run<n>: each loads with its robot's
    topics, calibration and settings, while what belongs to one recording is looked up by its folder's name."""

    dataset: str = '/d/V1.5'

    def test_go2_run_streams_from_its_folder_with_the_go2s_topics(self) -> None:
        _, _, _, odom = ConstellationDataLoaderSLAM.load_sensor_streams(self.dataset, "Go2_Run1", False, False)
        bag: Path = Path('/d/V1.5/data/Go2_Run1')
        self.assertEqual([call(bag, '/Go2/rgb'), call(bag, '/Go2/depth')], self.img_cls.from_ros2_bag.mock_calls)
        self.odom_cls.from_ros2_bag.assert_called_once_with(bag, '/utlidar/robot_odom', CoordinateFrame.FLU,
                                                            correct_clock=True)
        odom.crop_data.assert_not_called()

    def test_thunderstrike_run_streams_from_its_folder_with_the_drones_topics(self) -> None:
        ConstellationDataLoaderSLAM.load_sensor_streams(self.dataset, "Thunderstrike_Run0", False, False)
        bag: Path = Path('/d/V1.5/data/Thunderstrike_Run0')
        self.assertEqual([call(bag, '/camera0/color/image_raw'), call(bag, '/camera0/aligned_depth_to_color/image_raw')],
                         self.img_cls.from_ros2_bag.mock_calls)
        self.odom_cls.from_ros2_bag.assert_called_once_with(bag, '/visual_slam/tracking/odometry_level',
                                                            CoordinateFrame.FLU, correct_clock=False)

    def test_each_run_has_its_robots_calibration(self) -> None:
        for run, robot, topic in [("Go2_Run0", "Go2", '/Go2/camera_info'),
                                  ("Go2_Run12", "Go2", '/Go2/camera_info'),
                                  ("Thunderstrike_Run1", "Thunderstrike", '/camera0/color/camera_info')]:
            with self.subTest(run=run):
                self._reset()
                calibration: SensorCalibration = ConstellationDataLoaderSLAM.get_calibration(self.dataset, run)
                self.cam_cls.from_ros2_bag.assert_called_once_with(Path(f'/d/V1.5/data/{run}'), topic)
                expected: SensorCalibration = ConstellationDataLoaderSLAM.get_calibration(self.dataset, robot)
                np.testing.assert_array_equal(expected.T_O_to_OPT, calibration.T_O_to_OPT)
                np.testing.assert_array_equal(expected.T_OPT_to_FLU, calibration.T_OPT_to_FLU)

    def test_go2_run_antenna_and_thunderstrike_run_pitch(self) -> None:
        go2: SensorCalibration = ConstellationDataLoaderSLAM.get_calibration(self.dataset, "Go2_Run0")
        np.testing.assert_allclose(go2.T_OPT_to_FLU[:3, 3], [0.0, 0.0254, -0.3556], atol=1e-9)
        drone: SensorCalibration = ConstellationDataLoaderSLAM.get_calibration(self.dataset, "Thunderstrike_Run0")
        T_O_to_FLU: np.ndarray = drone.T_O_to_OPT @ drone.T_OPT_to_FLU
        c, s = 0.9477684100095857, 0.31895930929807
        np.testing.assert_allclose(T_O_to_FLU[:3, :3], [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], atol=1e-9)
        np.testing.assert_allclose(T_O_to_FLU[:3, :3].T @ T_O_to_FLU[:3, 3], [-0.3048, 0.0, -1.0668], atol=1e-9)

    def test_loading_two_runs_of_each_robot(self) -> None:
        runs: list = ["Go2_Run0", "Go2_Run1", "Thunderstrike_Run0", "Thunderstrike_Run1"]
        data, gt = ConstellationDataLoaderSLAM.load_data(self.dataset, runs, False, False, skip_ground_truth=True)
        self.assertEqual({}, gt)
        self.assertEqual(runs, list(data))
        for run, tol in zip(runs, [0.05, 0.05, 0.033, 0.033]):
            with self.subTest(run=run):
                params = data[run]._img_data.set_lookup_params.call_args.args[0]
                self.assertEqual(tol, params.time_tol)
        self.assertEqual([Path(f'/d/V1.5/data/{run}') for run in runs for _ in range(2)],
                         [c.args[0] for c in self.img_cls.from_ros2_bag.mock_calls])

    def test_older_version_run_reads_the_robots_topics_and_its_own_gpx(self) -> None:
        rgb, depth, _, odom = ConstellationDataLoaderSLAM.load_sensor_streams('/d/V1.0', "Go2_Run1", False, False)
        bag: Path = Path('/d/V1.0/data/Go2_Run1')
        self.assertEqual([call(bag, '/Go2/rgb'), call(bag, '/Go2/depth')], self.img_cls.from_ros2_bag.mock_calls)
        self.odom_cls.from_ros2_bag.assert_called_once_with(bag, '/Go2/odom', CoordinateFrame.FLU,
                                                            correct_clock=False)
        self.gnss_cls.from_gpx.assert_called_once_with(Path('/d/V1.0/data/Go2_Run1.gpx'), 'Go2_Run1',
                                                       self.gnss_cls.AltitudeReference.GEOID_EGM2008)
        # Go2 odometry is z-up already
        odom.apply_transformation_left_side.assert_not_called()

    def test_older_version_thunderstrike_run_is_gravity_aligned_like_thunderstrike(self) -> None:
        _, _, _, odom = ConstellationDataLoaderSLAM.load_sensor_streams('/d/V1.0', "Thunderstrike_Run0", False, False)
        np.testing.assert_array_equal(ConstellationDataLoaderSLAM._T_GW_to_W('/d/V1.0', "Thunderstrike"),
                                      odom.apply_transformation_left_side.call_args.args[0])
        self.assertEqual([call(Path('/d/V1.0/data/Thunderstrike_Run0'), '/Thunderstrike/rgb'),
                          call(Path('/d/V1.0/data/Thunderstrike_Run0'), '/Thunderstrike/depth')],
                         self.img_cls.from_ros2_bag.mock_calls)

    def test_one_recordings_settings_are_looked_up_by_its_folders_name(self) -> None:
        crops: dict = {"Go2": ("100.6", "101.0"), "Go2_Run1": ("100.7", "103.0")}
        with patch.dict(ConstellationDataLoaderSLAM.CROP_TIMES, {'V1.0': crops}):
            for run, start, end in [("Go2_Run1", '100.7', '103.0'), ("Go2", '100.6', '101.0')]:
                with self.subTest(run=run):
                    self._reset()
                    rgb, _, _, _ = ConstellationDataLoaderSLAM.load_sensor_streams('/d/V1.0', run, False, False)
                    self._assert_cropped(rgb, start, end)
            # A run without its own entry does not take its robot's
            self._reset()
            rgb, _, _, _ = ConstellationDataLoaderSLAM.load_sensor_streams('/d/V1.0', "Go2_Run0", False, False)
            self.gnss_cls.from_gpx.assert_called_once()
            self.assertEqual(Path('/d/V1.0/data/Go2_Run0.gpx'), self.gnss_cls.from_gpx.call_args.args[0])

    def test_results_odometry_is_looked_up_by_the_runs_name(self) -> None:
        with patch.dict(ConstellationDataLoaderSLAM.RESULTS_ODOM_METHOD, {'V1.1': {"Thunderstrike_Run1": 'DepthICP'}}):
            ConstellationDataLoaderSLAM.load_sensor_streams("/tt/V1.1", "Thunderstrike_Run1", False, False)
            self.odom_cls.from_tum.assert_called_once_with(
                Path('/tt/V1.1/results/DepthICP/Thunderstrike_Run1/V1.1.txt'), 'Thunderstrike_Run1/odom',
                'Thunderstrike_Run1/DepthICP', CoordinateFrame.FLU)
            self._reset()
            ConstellationDataLoaderSLAM.load_sensor_streams("/tt/V1.1", "Thunderstrike_Run0", False, False)
            self.odom_cls.from_tum.assert_not_called()

    def test_pitch_override_is_looked_up_by_the_runs_name(self) -> None:
        # V1.3 overrides Thunderstrike's pitch to 20 deg; its runs keep the robot's 18.6 deg unless listed themselves
        def pitch(run: str) -> float:
            T_O_to_FLU: np.ndarray = ConstellationDataLoaderSLAM._T_O_to_FLU(
                '/d/V1.3', run, ConstellationDataLoaderSLAM._T_O_to_OPT(run))
            return float(np.degrees(np.arctan2(T_O_to_FLU[2, 0], T_O_to_FLU[0, 0])))
        self.assertAlmostEqual(20.0, pitch("Thunderstrike"))
        self.assertAlmostEqual(18.6, pitch("Thunderstrike_Run0"))
        with patch.dict(ConstellationDataLoaderSLAM.FLU_PITCH_UP_DEG_BY_VERSION, {'V1.3': {"Thunderstrike_Run0": 7.0}}):
            self.assertAlmostEqual(7.0, pitch("Thunderstrike_Run0"))

    def test_versions_without_vicon_have_no_separate_ground_truth_frame(self) -> None:
        for dataset in ('/d/V1.0', '/d/V1.3', '/d/V1.5'):
            for run in ("Go2", "Thunderstrike_Run1"):
                with self.subTest(dataset=dataset, run=run):
                    self.assertIsNone(ConstellationDataLoaderSLAM.get_calibration(dataset, run).T_FLU_to_GTF)

    def test_robot_type(self) -> None:
        for run, robot in [("Go2", "Go2"), ("Go2_Run0", "Go2"), ("Go2_Run10", "Go2"),
                           ("Thunderstrike", "Thunderstrike"), ("Thunderstrike_Run3", "Thunderstrike")]:
            with self.subTest(run=run):
                self.assertEqual(robot, ConstellationDataLoaderSLAM._robot_type(run))
        with self.assertRaisesRegex(ValueError, r"^Unknown Constellation robot 'Go2_Run'; expected one of "
                                                r"\('Go2', 'Thunderstrike'\), or one followed by _Run<n>\.$"):
            ConstellationDataLoaderSLAM._robot_type("Go2_Run")


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestConstellationVicon(_ConstellationFixture):
    """V1.7: ground truth from each run's Vicon Tracker export and .xcp, with every stream cropped to where its bag
    and the VICON capture overlap."""

    # Every run's export, plus one whose name only starts like Go2_Run1's
    RUNS: list = ["Go2-Run0", "Go2-Run1", "Go2-Run10", "Thunderstrike-Run1"]

    def setUp(self) -> None:
        super().setUp()
        tmp: tempfile.TemporaryDirectory = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dataset: str = str(Path(tmp.name) / 'V1.7')
        self.vicon_dir: Path = Path(self.dataset) / 'data' / 'Ground_Truth_VICON_Tracker'
        self.vicon_dir.mkdir(parents=True)
        for run in self.RUNS:
            for suffix in ('.csv', '.xcp'):
                self._file(run, suffix).touch()

        # The bag spans 100-200 s and the capture 110-190 s, unless a test sets another
        module: str = 'robotdataprocess.data_loading.ConstellationDataLoaderSLAM'
        self.bag_cls: MagicMock = self.stack.enter_context(patch(f'{module}.Ros2BagWrapper'))
        self.bag_cls.return_value.get_time_span.return_value = (Decimal('100'), Decimal('200'))
        self.capture: MagicMock = self.stack.enter_context(patch(f'{module}.read_vicon_capture_times'))
        self.capture.return_value = (Decimal('110'), Decimal('190'))
        self.from_vicon: MagicMock = self.stack.enter_context(patch.object(PathData, 'from_vicon_tracker_csv'))

    def _file(self, run: str, suffix: str) -> Path:
        """The path of one run's export (.csv) or capture file (.xcp)."""
        return self.vicon_dir / f'LunarLab-Constellation-December14th-{run}{suffix}'

    def test_gt_pose_reads_the_runs_export_and_capture(self) -> None:
        for robot, run in [("Go2_Run1", "Go2-Run1"), ("Thunderstrike_Run1", "Thunderstrike-Run1")]:
            with self.subTest(robot=robot):
                self.from_vicon.reset_mock()
                gt: MagicMock = ConstellationDataLoaderSLAM.get_gt_pose(self.dataset, robot)
                self.from_vicon.assert_called_once_with(self._file(run, '.csv'), self._file(run, '.xcp'), 'vicon',
                                                        CoordinateFrame.FLU, -5)
                self.assertIs(self.from_vicon.return_value, gt)
                gt.crop_data.assert_called_once_with(Decimal('110'), Decimal('190'))
                params: SequentialDataLookupParams = lookup_params(gt)
                self.assertEqual((True, 1.0), (params.interp, params.time_tol))
        self.gnss_cls.from_gpx.assert_not_called()

    def test_a_run_needs_exactly_one_export(self) -> None:
        with self.assertRaisesRegex(ValueError, "Thunderstrike-Run0"):
            ConstellationDataLoaderSLAM.get_gt_pose(self.dataset, "Thunderstrike_Run0")
        (self.vicon_dir / 'copy-Go2-Run1.csv').touch()
        with self.assertRaisesRegex(ValueError, "Go2-Run1"):
            ConstellationDataLoaderSLAM.get_gt_pose(self.dataset, "Go2_Run1")

    def test_crop_is_where_the_bag_and_the_capture_overlap(self) -> None:
        bag: Path = Path(self.dataset) / 'data' / 'Go2_Run0'
        for capture, expected in [(('110', '190'), ('110', '190')), (('90', '210'), ('100', '200')),
                                  (('90', '150'), ('100', '150')), (('150', '250'), ('150', '200'))]:
            with self.subTest(capture=capture):
                self.capture.reset_mock()
                self.capture.return_value = tuple(Decimal(t) for t in capture)
                self.assertEqual(tuple(Decimal(t) for t in expected),
                                 ConstellationDataLoaderSLAM._crop_times(self.dataset, "Go2_Run0"))
                self.bag_cls.assert_called_with(bag, None)
                self.capture.assert_called_once_with(self._file('Go2-Run0', '.xcp'), -5)

    def test_a_capture_outside_the_bag_raises(self) -> None:
        for capture in [('200', '300'), ('20', '100'), ('300', '400')]:
            with self.subTest(capture=capture), self.assertRaisesRegex(ValueError, "overlap"):
                self.capture.return_value = tuple(Decimal(t) for t in capture)
                ConstellationDataLoaderSLAM._crop_times(self.dataset, "Go2_Run0")

    def test_streams_are_cropped_to_the_overlap(self) -> None:
        self.capture.return_value = (Decimal('90'), Decimal('150'))
        rgb, depth, _, odom = ConstellationDataLoaderSLAM.load_sensor_streams(self.dataset, "Go2_Run0", False, False)
        for stream in (rgb, depth, odom):
            self._assert_cropped(stream, '100', '150')

    def test_skipping_ground_truth_still_crops_to_the_overlap(self) -> None:
        data, gt = ConstellationDataLoaderSLAM.load_data(self.dataset, ["Go2_Run0"], False, False,
                                                         skip_ground_truth=True)
        self.assertEqual({}, gt)
        self._assert_cropped(data["Go2_Run0"]._pose_data, '110', '190')
        self.from_vicon.assert_not_called()

    # The FLU frame in the odometry child frame, at the camera: level for the Go2, the drone camera pitched up 18.6 deg
    C186, S186 = 0.9477684100095857, 0.31895930929807
    LEVEL_ROTATION: dict = {"Go2": np.eye(3), "Thunderstrike": np.array([[C186, 0.0, -S186], [0.0, 1.0, 0.0],
                                                                         [S186, 0.0, C186]])}

    def test_flu_frame_is_at_the_camera_with_level_flu_axes(self) -> None:
        for run, robot in [("Go2_Run0", "Go2"), ("Thunderstrike_Run1", "Thunderstrike")]:
            with self.subTest(run=run):
                calibration: SensorCalibration = ConstellationDataLoaderSLAM.get_calibration(self.dataset, run)
                T_O_to_FLU: np.ndarray = calibration.T_O_to_OPT @ calibration.T_OPT_to_FLU
                np.testing.assert_allclose(T_O_to_FLU[:3, 3], calibration.T_O_to_OPT[:3, 3], atol=1e-12)
                np.testing.assert_allclose(T_O_to_FLU[:3, :3], self.LEVEL_ROTATION[robot], atol=1e-9)

    def test_flu_to_ground_truth_is_the_fitted_vicon_body_pose(self) -> None:
        for run, robot in [("Go2_Run1", "Go2"), ("Thunderstrike_Run0", "Thunderstrike")]:
            with self.subTest(run=run):
                calibration: SensorCalibration = ConstellationDataLoaderSLAM.get_calibration(self.dataset, run)
                np.testing.assert_allclose(
                    calibration.T_O_to_OPT @ calibration.T_OPT_to_FLU @ calibration.T_FLU_to_GTF,
                    ConstellationDataLoaderSLAM.T_O_TO_VICON[robot], atol=1e-12)

    def test_vicon_body_poses_are_rigid_and_per_robot(self) -> None:
        poses: dict = ConstellationDataLoaderSLAM.T_O_TO_VICON
        self.assertEqual({"Go2", "Thunderstrike"}, set(poses))
        for robot, T in poses.items():
            with self.subTest(robot=robot):
                np.testing.assert_allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-12)
                self.assertAlmostEqual(np.linalg.det(T[:3, :3]), 1.0, places=12)
                np.testing.assert_array_equal(T[3], [0.0, 0.0, 0.0, 1.0])
        self.assertGreater(np.abs(poses["Go2"] - poses["Thunderstrike"]).max(), 0.1)

    def test_load_dataset_returns_ground_truth_in_the_flu_frame(self) -> None:
        """One VICON pose (a 90 deg yaw at (1, 2, 3)) comes back as the FLU frame's pose at that time."""
        H_vicon: np.ndarray = np.eye(4)
        H_vicon[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        H_vicon[:3, 3] = [1.0, 2.0, 3.0]
        self.from_vicon.return_value = PathData('vicon', [Decimal('150')], H_vicon[None, :3, 3],
                                                np.array([[0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)]]),
                                                CoordinateFrame.FLU)
        self.stack.enter_context(patch.object(ConstellationDataLoaderSLAM, 'get_path', return_value=self.dataset))
        _, gt = DataLoaderSLAM.load_dataset("constellation", "V1.7", "/h", ["Thunderstrike_Run1"], False, False)
        calibration: SensorCalibration = ConstellationDataLoaderSLAM.get_calibration(self.dataset, "Thunderstrike_Run1")
        T_O_to_FLU: np.ndarray = np.eye(4)
        T_O_to_FLU[:3, :3] = self.LEVEL_ROTATION["Thunderstrike"]
        T_O_to_FLU[:3, 3] = calibration.T_O_to_OPT[:3, 3]
        T_O_to_VICON: np.ndarray = ConstellationDataLoaderSLAM.T_O_TO_VICON["Thunderstrike"]
        expected: np.ndarray = H_vicon @ np.linalg.inv(T_O_to_VICON) @ T_O_to_FLU
        path: PathData = gt["Thunderstrike_Run1"]
        self.assertIs(self.from_vicon.return_value, path)
        np.testing.assert_allclose(np.array(path.positions[0], dtype=float), expected[:3, 3], atol=1e-9)
        np.testing.assert_allclose(R.from_quat(np.array(path.orientations[0], dtype=float)).as_matrix(),
                                   expected[:3, :3], atol=1e-9)

    def test_get_gt_pose_stays_in_the_vicon_frame(self) -> None:
        """Only load_data, which has the calibration, moves ground truth onto the FLU frame."""
        gt: MagicMock = ConstellationDataLoaderSLAM.get_gt_pose(self.dataset, "Go2_Run0")
        gt.apply_transformation_right_side.assert_not_called()


class TestConstellationGetPath(unittest.TestCase):
    """ConstellationDataLoaderSLAM.get_path: one directory per version."""

    def test_path(self) -> None:
        for version in ("V1.0", "V2.0"):
            with self.subTest(version=version):
                self.assertEqual(ConstellationDataLoaderSLAM.get_path(version, "/d"),
                                 Path(f'/d/Constellation_Dataset/{version}'))


if __name__ == "__main__":
    unittest.main()
