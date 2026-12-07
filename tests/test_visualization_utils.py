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

    def _download(self, lat_lon: np.ndarray, origin_lat_lon: np.ndarray, margin_m: float, server_extent: dict):
        """ Calls download_satellite_image with both HTTP calls mocked; returns its result, query, and saved path. """
        response = io.BytesIO(json.dumps({'href': 'https://example.com/img.png', 'extent': server_extent}).encode())
        image_path = Path('unused.png')
        with mock.patch('urllib.request.urlopen', return_value=response) as urlopen, \
             mock.patch('urllib.request.urlretrieve') as urlretrieve:
            result = visualization_utils.download_satellite_image(lat_lon, origin_lat_lon, margin_m, image_path)
        query = urllib.parse.parse_qs(urllib.parse.urlparse(urlopen.call_args[0][0]).query)
        urlretrieve.assert_called_once_with('https://example.com/img.png', image_path)
        return result, query

    def test_equator(self):
        """ Test the requested box, its 1600 px wide side, and returned extent where Mercator units are true meters. """
        # 0.01 deg of longitude at the equator is 6378137 * pi / 180 * 0.01 = 1113.19491 m
        lat_lon = np.array([[0.0, 0.0], [0.0, 0.01]])
        (x_edge, center), query = self._download(lat_lon, np.array([0.0, 0.0]), 10.0,
                                                 {'xmin': -20.0, 'xmax': 140.0, 'ymin': -30.0, 'ymax': 10.0})

        np.testing.assert_allclose([float(v) for v in query['bbox'][0].split(',')],
                                   [-10.0, -10.0, 1123.19491, 10.0], rtol=0, atol=1e-4)
        self.assertEqual(query['bboxSR'], ['3857'])
        self.assertEqual(query['imageSR'], ['3857'])
        # 20 m tall at 1133.19491 m / 1600 px is 28.24 px
        self.assertEqual(query['size'], ['1600,28'])
        self.assertEqual(query['format'], ['png'])
        self.assertAlmostEqual(x_edge, 80.0)
        np.testing.assert_allclose(center, (60.0, -10.0), rtol=0, atol=1e-6)

    def test_tall_box_caps_height(self):
        """ Test that a box taller than wide gets its 1600 px on the height, not the width. """
        # 0.01 deg of latitude at the equator is 1113.19491 m in Mercator y (curvature adds only ~2e-6 m)
        (_, _), query = self._download(np.array([[0.0, 0.0], [0.01, 0.0]]), np.array([0.0, 0.0]), 10.0,
                                       {'xmin': -10.0, 'xmax': 10.0, 'ymin': -10.0, 'ymax': 1123.0})
        self.assertEqual(query['size'], ['28,1600'])

    def test_scales_by_cos_latitude(self):
        """ Test that at 60 deg (cos = 0.5) the margin doubles in Mercator units and the extent halves in meters. """
        # Mercator y at 60 deg is 6378137 * ln(tan(75 deg)) = 8399737.889818 m
        y0 = 8399737.889818
        (x_edge, center), query = self._download(np.array([[60.0, 0.0]]), np.array([60.0, 0.0]), 10.0,
                                                 {'xmin': -20.0, 'xmax': 20.0, 'ymin': y0, 'ymax': y0 + 80.0})

        np.testing.assert_allclose([float(v) for v in query['bbox'][0].split(',')],
                                   [-20.0, y0 - 20.0, 20.0, y0 + 20.0], rtol=0, atol=1e-3)
        # The 40 Mercator m box would be 0.025 m/px at 1600 px, finer than the server's limit, so 40 / 0.15 = 267 px
        self.assertEqual(query['size'], ['267,267'])
        self.assertAlmostEqual(x_edge, 10.0)
        np.testing.assert_allclose(center, (0.0, 20.0), rtol=0, atol=1e-3)

@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestAddSatelliteAttribution(unittest.TestCase):

    def test_credit_text_and_style(self):
        """ Test that one credit is drawn in the bottom-left axes corner, white on a translucent black box. """
        for fontsize in [6, 12]:
            with self.subTest(fontsize=fontsize):
                fig, ax = plt.subplots()
                visualization_utils.add_satellite_attribution(ax, fontsize)

                self.assertEqual(len(ax.texts), 1)
                text = ax.texts[0]
                self.assertEqual(text.get_text(),
                                 "Source: Esri, Vantor, Earthstar Geographics, and the GIS User Community")
                self.assertEqual(text.get_position(), (0.01, 0.01))
                self.assertIs(text.get_transform(), ax.transAxes)
                self.assertEqual(text.get_fontsize(), fontsize)
                self.assertEqual(text.get_color(), 'white')
                box = text.get_bbox_patch()
                self.assertEqual(box.get_facecolor(), (0.0, 0.0, 0.0, 0.5))
                self.assertEqual(box.get_edgecolor()[3], 0.0)
                plt.close(fig)

if __name__ == '__main__':
    unittest.main()
