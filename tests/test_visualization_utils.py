import matplotlib
matplotlib.use('Agg')

import io
import json
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path
import tempfile
from typing import List, Optional
import unittest
from unittest import mock
import urllib.parse
from robotdataprocess.utils import visualization_utils

@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestBuildColorPalette(unittest.TestCase):

    def test_palette_length_and_lightness_range(self):
        """ Test that each color gets a 20-entry palette running from dark to light. """
        paletteList = visualization_utils.build_color_palette(['#FF0000', '#00FF00'])
        self.assertEqual(len(paletteList), 2)
        for palette in paletteList:
            self.assertEqual(len(palette), 20)
            # Darkest entry should be near black, lightest near white
            np.testing.assert_allclose(palette[0], (0.0, 0.0, 0.0), atol=1e-6)
            np.testing.assert_allclose(palette[-1], (1.0, 1.0, 1.0), atol=1e-6)

    def test_palette_preserves_hue(self):
        """ Test that the mid-lightness entry roughly matches the input color. """
        paletteList = visualization_utils.build_color_palette(['#FF0000'])
        mid = paletteList[0][9]
        # Pure red at moderate lightness should stay red-dominant
        self.assertGreater(mid[0], mid[1])
        self.assertGreater(mid[0], mid[2])

@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestDrawBackgroundImage(unittest.TestCase):

    def test_missing_x_edge_raises(self):
        """ Test ValueError when background_image_x_edge isn't provided. """
        fig, ax = plt.subplots()
        try:
            with self.assertRaises(ValueError):
                visualization_utils.draw_background_image(ax, "unused.png", None, None)
        finally:
            plt.close(fig)

    def test_extent_matches_image_aspect(self):
        """ Test the returned extent respects x_edge and the image's own aspect ratio. """
        img_data = np.random.randint(0, 255, (100, 200, 3), dtype=np.uint8)
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            mpimg.imsave(f.name, img_data)
            tmp_img = f.name

        fig, ax = plt.subplots()
        try:
            extent = visualization_utils.draw_background_image(ax, tmp_img, 10.0, None)
            x_min, x_max, y_min, y_max = extent
            self.assertAlmostEqual(x_min, -10.0)
            self.assertAlmostEqual(x_max, 10.0)
            # y_extent = x_edge / w * h = 10 / 200 * 100 = 5
            self.assertAlmostEqual(y_min, -5.0)
            self.assertAlmostEqual(y_max, 5.0)
        finally:
            plt.close(fig)
            os.remove(tmp_img)

    def test_extent_offsets_shift_center(self):
        """ Test that background_image_extent_offsets shifts the image center. """
        img_data = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            mpimg.imsave(f.name, img_data)
            tmp_img = f.name

        fig, ax = plt.subplots()
        try:
            extent = visualization_utils.draw_background_image(ax, tmp_img, 10.0, (100.0, -50.0))
            x_min, x_max, y_min, y_max = extent
            self.assertAlmostEqual(x_min, 90.0)
            self.assertAlmostEqual(x_max, 110.0)
            self.assertAlmostEqual(y_min, -60.0)
            self.assertAlmostEqual(y_max, -40.0)
        finally:
            plt.close(fig)
            os.remove(tmp_img)

@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestComputeBoundsAndAspect(unittest.TestCase):

    def test_widens_short_height(self):
        """ Test that a too-tall region gets its width widened to match target_ar. """
        xy = np.array([[0.0, 0.0], [1.0, 10.0]])
        (x_min, x_max), (y_min, y_max) = visualization_utils.compute_bounds_and_aspect([xy], target_ar=1.5)
        width = x_max - x_min
        height = y_max - y_min
        self.assertAlmostEqual(width / height, 1.5, places=5)

    def test_widens_short_width(self):
        """ Test that a too-wide region gets its height widened to match target_ar. """
        xy = np.array([[0.0, 0.0], [10.0, 1.0]])
        (x_min, x_max), (y_min, y_max) = visualization_utils.compute_bounds_and_aspect([xy], target_ar=1.5)
        width = x_max - x_min
        height = y_max - y_min
        self.assertAlmostEqual(width / height, 1.5, places=5)

    def test_combines_multiple_trajectories(self):
        """ Test that bounds are computed across all given trajectories, not just the first. """
        xy1 = np.array([[0.0, 0.0], [1.0, 1.0]])
        xy2 = np.array([[-5.0, -5.0], [5.0, 5.0]])
        (x_min, x_max), (y_min, y_max) = visualization_utils.compute_bounds_and_aspect([xy1, xy2])
        self.assertLessEqual(x_min, -5.0)
        self.assertGreaterEqual(x_max, 5.0)

@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestDownloadSatelliteImage(unittest.TestCase):

    def _download(self, lat_lon: np.ndarray, origin_lat_lon: np.ndarray, margin_m: float, server_extent: dict,
                  rasters: Optional[List[dict]] = None):
        """
        Calls download_satellite_image with the catalog query, export, and image download all mocked; returns its
        result, the catalog query's path and parameters, and the export's path and parameters.
        """
        if rasters is None:
            rasters = [{'State': 'GA', 'Year': 2023}]
        catalog = io.BytesIO(json.dumps({'features': [{'attributes': r} for r in rasters]}).encode())
        export =io.BytesIO(json.dumps({'href': 'https://example.com/img.png', 'extent': server_extent}).encode())
        image_path = Path('unused.png')
        with mock.patch('urllib.request.urlopen', side_effect=[catalog, export]) as urlopen, \
             mock.patch('urllib.request.urlretrieve') as urlretrieve:
            result = visualization_utils.download_satellite_image(lat_lon, origin_lat_lon, margin_m, image_path)
        self.assertEqual(urlopen.call_count, 2)
        query_url = urllib.parse.urlparse(urlopen.call_args_list[0][0][0])
        export_url = urllib.parse.urlparse(urlopen.call_args_list[1][0][0])
        urlretrieve.assert_called_once_with('https://example.com/img.png', image_path)
        return (result, (query_url._replace(query='').geturl(), urllib.parse.parse_qs(query_url.query)),
                (export_url._replace(query='').geturl(), urllib.parse.parse_qs(export_url.query)))

    def _assert_raises_before_download(self, rasters: list, message_regex: str):
        """ Asserts download_satellite_image raises ValueError matching message_regex, never requesting the image. """
        catalog = io.BytesIO(json.dumps({'features': [{'attributes': r} for r in rasters]}).encode())
        with mock.patch('urllib.request.urlopen', side_effect=[catalog]) as urlopen, \
             mock.patch('urllib.request.urlretrieve') as urlretrieve:
            with self.assertRaisesRegex(ValueError, message_regex):
                visualization_utils.download_satellite_image(np.array([[0.0, 0.0]]), np.array([0.0, 0.0]), 10.0,
                                                             Path('unused.png'))
        self.assertEqual(urlopen.call_count, 1)
        urlretrieve.assert_not_called()

    def test_equator(self):
        """ Test the requested box, its 1600 px wide side, and returned extent where Mercator units are true meters. """
        # 0.01 deg of longitude at the equator is 6378137 * pi / 180 * 0.01 = 1113.19491 m
        lat_lon = np.array([[0.0, 0.0], [0.0, 0.01]])
        (x_edge, center), (query_path, query), (export_path, export) = self._download(
            lat_lon, np.array([0.0, 0.0]), 10.0, {'xmin': -20.0, 'xmax': 140.0, 'ymin': -30.0, 'ymax': 10.0})

        self.assertEqual(query_path,
                         'https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer/query')
        self.assertEqual(sorted(query.keys()), ['f', 'geometry', 'geometryType', 'inSR', 'outFields', 'returnGeometry',
                                                'spatialRel', 'where'])
        np.testing.assert_allclose([float(v) for v in query['geometry'][0].split(',')],
                                   [-10.0, -10.0, 1123.19491, 10.0], rtol=0, atol=1e-4)
        self.assertEqual(query['geometryType'], ['esriGeometryEnvelope'])
        self.assertEqual(query['inSR'], ['3857'])
        self.assertEqual(query['spatialRel'], ['esriSpatialRelIntersects'])
        self.assertEqual(query['where'], ['Category=1'])
        self.assertEqual(query['outFields'], ['State,Year'])
        self.assertEqual(query['returnGeometry'], ['false'])
        self.assertEqual(query['f'], ['json'])

        self.assertEqual(export_path,
                         'https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer/exportImage')
        np.testing.assert_allclose([float(v) for v in export['bbox'][0].split(',')],
                                   [-10.0, -10.0, 1123.19491, 10.0], rtol=0, atol=1e-4)
        self.assertEqual(export['bboxSR'], ['3857'])
        self.assertEqual(export['imageSR'], ['3857'])
        # 20 m tall at 1133.19491 m / 1600 px is 28.24 px
        self.assertEqual(export['size'], ['1600,28'])
        self.assertEqual(export['format'], ['png'])
        self.assertEqual(export['f'], ['json'])
        self.assertAlmostEqual(x_edge, 80.0)
        np.testing.assert_allclose(center, (60.0, -10.0), rtol=0, atol=1e-6)

    def test_tall_box_caps_height(self):
        """ Test that a box taller than wide gets its 1600 px on the height, not the width. """
        # 0.01 deg of latitude at the equator is 1113.19491 m in Mercator y (curvature adds only ~2e-6 m)
        _, _, (_, export) = self._download(np.array([[0.0, 0.0], [0.01, 0.0]]), np.array([0.0, 0.0]), 10.0,
                                           {'xmin': -10.0, 'xmax': 10.0, 'ymin': -10.0, 'ymax': 1123.0})
        self.assertEqual(export['size'], ['28,1600'])

    def test_scales_by_cos_latitude(self):
        """ Test that at 60 deg (cos = 0.5) the margin doubles in Mercator units and the extent halves in meters. """
        # Mercator y at 60 deg is 6378137 * ln(tan(75 deg)) = 8399737.889818 m
        y0 = 8399737.889818
        (x_edge, center), (_, query), (_, export) = self._download(
            np.array([[60.0, 0.0]]), np.array([60.0, 0.0]), 10.0,
            {'xmin': -20.0, 'xmax': 20.0, 'ymin': y0, 'ymax': y0 + 80.0})

        np.testing.assert_allclose([float(v) for v in query['geometry'][0].split(',')],
                                   [-20.0, y0 - 20.0, 20.0, y0 + 20.0], rtol=0, atol=1e-3)
        np.testing.assert_allclose([float(v) for v in export['bbox'][0].split(',')],
                                   [-20.0, y0 - 20.0, 20.0, y0 + 20.0], rtol=0, atol=1e-3)
        # The 40 Mercator m box would be 0.025 m/px at 1600 px, finer than NAIP's 0.3 m pixels, so 40 / 0.3 = 133 px
        self.assertEqual(export['size'], ['133,133'])
        self.assertAlmostEqual(x_edge, 10.0)
        np.testing.assert_allclose(center, (0.0, 20.0), rtol=0, atol=1e-3)

    def test_permitted_rasters_download(self):
        """ Test that boxes over only permitted rasters download, including Hawaii from 2017 on. """
        for rasters in [[{'State': 'GA', 'Year': 2023}], [{'State': 'HI', 'Year': 2017}],
                        [{'State': 'GA', 'Year': 2023}, {'State': 'HI', 'Year': 2021}]]:
            with self.subTest(rasters=rasters):
                (x_edge, _), _, _ = self._download(np.array([[0.0, 0.0]]), np.array([0.0, 0.0]), 10.0,
                                                   {'xmin': -20.0, 'xmax': 20.0, 'ymin': -20.0, 'ymax': 20.0},
                                                   rasters)
                self.assertAlmostEqual(x_edge, 20.0)

    def test_alaska_raises(self):
        """ Test that any Alaska raster under the box raises, even when it is not the first one. """
        for rasters in [[{'State': 'AK', 'Year': 2020}],
                        [{'State': 'GA', 'Year': 2023}, {'State': 'AK', 'Year': 2020}]]:
            with self.subTest(rasters=rasters):
                self._assert_raises_before_download(rasters, 'Alaska')

    def test_hawaii_before_2017_raises(self):
        """ Test that a Hawaii raster from before 2017, or of unknown year, raises, even when it is not the first. """
        for rasters in [[{'State': 'HI', 'Year': 2016}], [{'State': 'HI', 'Year': 2013}],
                        [{'State': 'HI', 'Year': None}],
                        [{'State': 'HI', 'Year': 2020}, {'State': 'HI', 'Year': 2016}]]:
            with self.subTest(rasters=rasters):
                self._assert_raises_before_download(rasters, 'Hawaii')

    def test_no_coverage_raises(self):
        """ Test that a box with no NAIP Plus rasters under it raises. """
        self._assert_raises_before_download([], 'No NAIP Plus imagery')

if __name__ == '__main__':
    unittest.main()
