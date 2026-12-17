from contextlib import ExitStack
import inspect
import os
from pathlib import Path
from robotdataprocess.data_loading.AirMuseumDataLoaderSLAM import AirMuseumDataLoaderSLAM
from robotdataprocess.data_loading.ConstellationDataLoaderSLAM import ConstellationDataLoaderSLAM
from robotdataprocess.data_loading.DataLoaderSLAM import DataLoaderSLAM
from robotdataprocess.data_loading.HerculesDataLoaderSLAM import HerculesDataLoaderSLAM
from robotdataprocess.data_loading.KimeraMultiDataLoaderSLAM import KimeraMultiDataLoaderSLAM
import unittest
from unittest.mock import MagicMock, patch


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestLoadDataset(unittest.TestCase):
    """DataLoaderSLAM.load_dataset sends exactly the right arguments to exactly one subclass loader."""

    def setUp(self) -> None:
        # Every subclass load_data is mocked and returns its own sentinel, so dispatch is visible by identity
        self.stack: ExitStack = ExitStack()
        self.addCleanup(self.stack.close)
        self.load_mocks: dict = {}
        self.results: dict = {}
        for name, loader in [("airmuseum", AirMuseumDataLoaderSLAM), ("hercules", HerculesDataLoaderSLAM),
                             ("kimera_multi", KimeraMultiDataLoaderSLAM),
                             ("constellation", ConstellationDataLoaderSLAM)]:
            result: object = object()
            load_mock: MagicMock = self.stack.enter_context(patch.object(loader, 'load_data', return_value=result))
            self.load_mocks[name] = load_mock
            self.results[name] = result

        # Unique sentinels for every pass-through argument, so any positional swap is caught
        self.s_robots: object = object()
        self.s_lidar: object = object()
        self.s_gt: object = object()
        self.s_si: object = object()
        self.s_so: object = object()
        self.s_sg: object = object()

    def _call(self, name: str, ver: str, home: str = "/h") -> object:
        """Calls load_dataset with every optional flag given explicitly as a sentinel."""
        return DataLoaderSLAM.load_dataset(name, ver, home, self.s_robots, self.s_lidar, self.s_gt,
                                           self.s_si, self.s_so, self.s_sg)

    def _assert_only_called(self, name: str) -> None:
        """Asserts that no loader other than the named one had load_data called."""
        for other, load_mock in self.load_mocks.items():
            if other != name:
                load_mock.assert_not_called()

    def test_airmuseum_dispatch(self) -> None:
        out: object = self._call("airmuseum", "seqA")
        self.load_mocks["airmuseum"].assert_called_once_with(
            Path('/h/data/AirMuseum_dataset/seqA'), self.s_robots, self.s_lidar, self.s_gt,
            self.s_si, self.s_so, self.s_sg)
        self.assertIs(out, self.results["airmuseum"])
        self._assert_only_called("airmuseum")

    def test_hercules_dispatch_replicate_true(self) -> None:
        out: object = self._call("hercules", "V2.4.F")
        self.load_mocks["hercules"].assert_called_once_with(
            Path('/h/data/Hercules_datasets/V2.4.F'), self.s_robots, self.s_lidar, self.s_gt,
            self.s_si, self.s_so, self.s_sg, replicate_hercules=True)
        self.assertIs(out, self.results["hercules"])
        self._assert_only_called("hercules")

    def test_hercules_smalltown_replicate_false(self) -> None:
        self._call("hercules", "SmallTownSequence")
        self.load_mocks["hercules"].assert_called_once_with(
            Path('/h/data/Hercules_datasets/SmallTownSequence'), self.s_robots, self.s_lidar, self.s_gt,
            self.s_si, self.s_so, self.s_sg, replicate_hercules=False)

    def test_hercules_replicate_case_sensitive(self) -> None:
        self._call("hercules", "smalltownsequence")
        self.assertEqual(self.load_mocks["hercules"].call_args.kwargs, {'replicate_hercules': True})

    def test_kimera_dispatch(self) -> None:
        out: object = self._call("kimera_multi", "campus_tunnels_1207_compressed")
        self.load_mocks["kimera_multi"].assert_called_once_with(
            Path('/h/data/Kimera-Multi_Dataset/data'), self.s_robots, self.s_lidar, self.s_gt,
            self.s_si, self.s_so, self.s_sg, sequence='campus_tunnels_1207_compressed')
        self.assertIs(out, self.results["kimera_multi"])
        self._assert_only_called("kimera_multi")

    def test_constellation_dispatch(self) -> None:
        out: object = self._call("constellation", "V1.0")
        self.load_mocks["constellation"].assert_called_once_with(
            Path('/h/data/Constellation_Dataset/V1.0'), self.s_robots, self.s_lidar, self.s_gt,
            self.s_si, self.s_so, self.s_sg)
        self.assertIs(out, self.results["constellation"])
        self._assert_only_called("constellation")

    def test_defaults_forwarded(self) -> None:
        DataLoaderSLAM.load_dataset("hercules", "V2.4.F", "/h", self.s_robots, self.s_lidar, self.s_gt)
        self.load_mocks["hercules"].assert_called_once_with(
            Path('/h/data/Hercules_datasets/V2.4.F'), self.s_robots, self.s_lidar, self.s_gt,
            False, False, False, replicate_hercules=True)

    def test_get_path_arg_order(self) -> None:
        path_sentinel: object = object()
        with patch.object(HerculesDataLoaderSLAM, 'get_path', return_value=path_sentinel) as get_path_mock:
            self._call("hercules", "V", "H")
        get_path_mock.assert_called_once_with("V", "H")
        self.assertIs(self.load_mocks["hercules"].call_args.args[0], path_sentinel)

    def test_unknown_name_raises(self) -> None:
        get_path_mocks: list = []
        for loader in [AirMuseumDataLoaderSLAM, HerculesDataLoaderSLAM, KimeraMultiDataLoaderSLAM,
                       ConstellationDataLoaderSLAM]:
            get_path_mocks.append(self.stack.enter_context(patch.object(loader, 'get_path')))
        for name in ["", "Hercules", "kimera-multi", "air_museum", "Constellation", "techtower", "unknown"]:
            with self.subTest(name=name):
                with self.assertRaises(NotImplementedError) as ctx:
                    self._call(name, "V2.4.F")
                self.assertIn(f"{name} not currently supported", str(ctx.exception))
        for load_mock in self.load_mocks.values():
            load_mock.assert_not_called()
        for get_path_mock in get_path_mocks:
            get_path_mock.assert_not_called()


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestLoaderKwargs(unittest.TestCase):
    """DataLoaderSLAM.loader_kwargs gives each family's dataset-specific loader arguments, as load_dataset passes them."""

    def test_each_family(self) -> None:
        cases: list = [("hercules", "V2.4.F", {'replicate_hercules': True}),
                       ("hercules", "SmallTownSequence", {'replicate_hercules': False}),
                       ("hercules", "smalltownsequence", {'replicate_hercules': True}),
                       ("kimera_multi", "campus_tunnels_1207_compressed",
                        {'sequence': 'campus_tunnels_1207_compressed'}),
                       ("airmuseum", "seqA", {}), ("constellation", "V1.0", {})]
        for name, ver, expected in cases:
            with self.subTest(name=name, ver=ver):
                self.assertEqual(DataLoaderSLAM.loader_kwargs(name, ver), expected)

    def test_unknown_name_raises(self) -> None:
        with self.assertRaises(NotImplementedError):
            DataLoaderSLAM.loader_kwargs("techtower", "V1")

    def test_every_loader_function_takes_them(self) -> None:
        """A caller can pass loader_kwargs to each of a family's per-robot functions, as the base class promises."""
        for name, ver in [("hercules", "V2.4.F"), ("kimera_multi", "campus"), ("airmuseum", "seqA"),
                          ("constellation", "V1.0")]:
            loader: type = DataLoaderSLAM.loader_for(name)
            kwargs: dict = DataLoaderSLAM.loader_kwargs(name, ver)
            with self.subTest(name=name):
                inspect.signature(loader.get_calibration).bind("/d", "r", **kwargs)
                inspect.signature(loader.get_gt_pose).bind("/d", "r", **kwargs)
                inspect.signature(loader.load_sensor_streams).bind("/d", "r", False, False, **kwargs)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestBaseClassAbstractMethods(unittest.TestCase):
    """The base DataLoaderSLAM's load_data and get_path must be overridden, so calling them directly raises."""

    def test_load_data_raises(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "load_data must be called on a DataLoaderSLAM subclass"):
            DataLoaderSLAM.load_data("/ds", ["r"], False, False)

    def test_get_path_raises(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "get_path must be called on a DataLoaderSLAM subclass"):
            DataLoaderSLAM.get_path("v", "/home/u")

    def test_get_calibration_raises(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "get_calibration must be called on a DataLoaderSLAM subclass"):
            DataLoaderSLAM.get_calibration("/ds", "r")

    def test_get_gt_pose_raises(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "get_gt_pose must be called on a DataLoaderSLAM subclass"):
            DataLoaderSLAM.get_gt_pose("/ds", "r")

    def test_load_sensor_streams_raises(self) -> None:
        with self.assertRaisesRegex(NotImplementedError,
                                    "load_sensor_streams must be called on a DataLoaderSLAM subclass"):
            DataLoaderSLAM.load_sensor_streams("/ds", "r", False, False)


if __name__ == '__main__':
    unittest.main()
