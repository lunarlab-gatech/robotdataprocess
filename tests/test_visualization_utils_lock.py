import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path
from robotdataprocess.utils import visualization_utils
import tempfile
import unittest
from unittest import mock


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestDarkenColorLock(unittest.TestCase):

    def test_hex_color_scales_lightness(self):
        """ Test #CC6633 (HLS l=0.5, s=0.6) darkens to l=0.3, i.e. every channel times 0.6 for this hue. """
        result = visualization_utils.darken_color('#CC6633')
        self.assertEqual(result, (0.48, 0.24, 0.12))

    def test_custom_amount_and_tuple_input(self):
        """ Test an RGB tuple with amount=0.5 halves every channel (hand-computed: l 0.5 -> 0.25). """
        result = visualization_utils.darken_color((0.8, 0.4, 0.2), 0.5)
        np.testing.assert_allclose(result, (0.4, 0.2, 0.1), rtol=0, atol=1e-15)
        self.assertEqual(result, (0.4, 0.2, 0.09999999999999998))

    def test_amount_one_is_identity_for_named_color(self):
        """ Test amount=1.0 leaves the named color 'red' unchanged. """
        self.assertEqual(visualization_utils.darken_color('red', 1.0), (1.0, 0.0, 0.0))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestBuildColorPaletteLock(unittest.TestCase):

    def test_exact_entries(self):
        """ Test exact palette entries, with entry 5 hand-checked at lightness 5/19 for #CC6633 (h=1/18, s=0.6). """
        paletteList = visualization_utils.build_color_palette(['#CC6633', '#3366CC'])
        self.assertEqual(len(paletteList), 2)

        # Hand-computed: l=5/19, m2=l*1.6, m1=2l-m2, r=m2, g=m1+(m2-m1)/3, b=m1
        lightness = 5.0 / 19.0
        m2 = lightness * 1.6
        m1 = 2 * lightness - m2
        np.testing.assert_allclose(paletteList[0][5], (m2, m1 + (m2 - m1) / 3.0, m1), rtol=0, atol=1e-12)
        self.assertEqual(paletteList[0][5], (0.42105263157894735, 0.21052631578947367, 0.10526315789473684))
        self.assertEqual(paletteList[1][10], (0.24210526315789482, 0.4315789473684208, 0.8105263157894735))
        self.assertEqual(paletteList[0][19], (1.0, 1.0, 1.0))
        self.assertEqual(paletteList[1][0], (0.0, 0.0, 0.0))

    def test_empty_list(self):
        """ Test an empty color list gives an empty palette list. """
        self.assertEqual(visualization_utils.build_color_palette([]), [])


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestComputeBoundsAndAspectLock(unittest.TestCase):

    def test_too_wide_expands_y(self):
        """ Test a 2x1 box (padded 2.2 x 1.1, ar 2 > 1.5) grows y symmetrically to height 2.2 / 1.5. """
        xy = np.array([[2.0, 1.0], [0.0, 0.0]])
        (x_min, x_max), (y_min, y_max) = visualization_utils.compute_bounds_and_aspect([xy], target_ar=1.5)
        self.assertEqual((x_min, x_max), (-0.1, 2.1))
        self.assertEqual((y_min, y_max), (-0.23333333333333334, 1.2333333333333334))
        np.testing.assert_allclose([y_min, y_max], [0.5 - 2.2 / 3.0, 0.5 + 2.2 / 3.0], rtol=0, atol=1e-12)

    def test_too_tall_expands_x(self):
        """ Test a 1x2 box (padded 1.1 x 2.2, ar 0.5 < 1.5) grows x symmetrically to width 3.3. """
        xy = np.array([[0.0, 0.0], [1.0, 2.0]])
        (x_min, x_max), (y_min, y_max) = visualization_utils.compute_bounds_and_aspect([xy], target_ar=1.5)
        self.assertEqual((x_min, x_max), (-1.1500000000000001, 2.1500000000000004))
        self.assertEqual((y_min, y_max), (-0.1, 2.1))
        np.testing.assert_allclose([x_min, x_max], [0.5 - 1.65, 0.5 + 1.65], rtol=0, atol=1e-12)

    def test_exact_aspect_left_unchanged(self):
        """ Test boxes already at target_ar get only the 5% padding (equality branch). """
        xy = np.array([[0.0, 0.0], [4.0, 2.0]])
        self.assertEqual(visualization_utils.compute_bounds_and_aspect([xy], target_ar=2.0), ((-0.2, 4.2), (-0.1, 2.1)))
        xy_square = np.array([[1.0, 1.0], [0.0, 0.0]])
        self.assertEqual(visualization_utils.compute_bounds_and_aspect([xy_square], target_ar=1.0),
                         ((-0.05, 1.05), (-0.05, 1.05)))

    def test_multiple_trajectories_exact(self):
        """ Test bounds are taken over the union of trajectories (second one sets the min corner). """
        xy1 = np.array([[0.0, 0.0], [4.0, 2.0]])
        xy2 = np.array([[-4.0, -2.0]])
        bounds = visualization_utils.compute_bounds_and_aspect([xy1, xy2], target_ar=2.0)
        np.testing.assert_allclose(np.array(bounds), [[-4.4, 4.4], [-2.2, 2.2]], rtol=0, atol=1e-12)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestDrawBackgroundImageLock(unittest.TestCase):

    def test_zero_x_edge_raises(self):
        """ Test x_edge of 0.0 raises too, since the check is on falsiness rather than None. """
        fig, ax = plt.subplots()
        try:
            with self.assertRaisesRegex(ValueError, "background_image_x_edge"):
                visualization_utils.draw_background_image(ax, "unused.png", 0.0, (1.0, 1.0))
        finally:
            plt.close(fig)

    def test_imshow_arguments(self):
        """ Test the image is drawn with origin='upper', the returned extent, full alpha, and zorder 0. """
        img_data = np.zeros((2, 4, 3), dtype=np.uint8)
        img_data[0, 0] = [255, 0, 0]
        with tempfile.TemporaryDirectory() as tmp_dir:
            img_path = Path(tmp_dir) / 'bg.png'
            mpimg.imsave(img_path, img_data)
            ax = mock.MagicMock()
            extent = visualization_utils.draw_background_image(ax, str(img_path), 8.0, (1.0, -2.0))

        # y extent = 8 / 4 * 2 = 4, shifted by (1, -2)
        self.assertEqual(extent, [-7.0, 9.0, -6.0, 2.0])
        ax.imshow.assert_called_once()
        self.assertEqual(ax.imshow.call_args.kwargs, {'extent': [-7.0, 9.0, -6.0, 2.0], 'origin': 'upper',
                                                     'alpha': 1.0, 'zorder': 0})
        drawn = ax.imshow.call_args.args[0]
        self.assertEqual(drawn.shape[:2], (2, 4))
        np.testing.assert_array_equal(drawn[0, 0, :3], [1.0, 0.0, 0.0])
        np.testing.assert_array_equal(drawn[1, 3, :3], [0.0, 0.0, 0.0])


if __name__ == '__main__':
    unittest.main()
