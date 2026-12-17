from decimal import Decimal
import numpy as np
import os
from pathlib import Path
from robotdataprocess.data_types.ImageData.ImageData import ImageData
from robotdataprocess.data_types.ImageData.ImageDataInMemory import ImageDataInMemory
from robotdataprocess.utils.VideoGenerator import VideoGenerator
from typing import List, Optional, Tuple
import unittest
import unittest.mock


def _feed(values: List[int], times: List[float], height: int = 2, width: int = 3) -> ImageDataInMemory:
    """ A Mono8 feed whose every frame is filled with its value, at the given timestamps. """
    images: np.ndarray = np.stack([np.full((height, width), v, dtype=np.uint8) for v in values])
    return ImageDataInMemory('cam', [Decimal(str(t)) for t in times], height, width, ImageData.ImageEncoding.Mono8,
                             images)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestGenerateGridSensorVideo(unittest.TestCase):
    """ Tiles feeds row-major into a grid, each from its own start at one shared speed, letterboxed and labelled. """

    OUT: Path = Path('/tmp/grid.mp4')

    def run_grid(self, feeds: List[ImageData], grid_shape: Tuple[int, int], fps: float, video_duration_sec: float,
                 **kwargs) -> Tuple[unittest.mock.MagicMock, List[np.ndarray]]:
        """ Runs generate_grid_sensor_video with the writer faked; returns (open_video_writer mock, written frames). """
        frames: List[np.ndarray] = []
        writer = unittest.mock.MagicMock()
        writer.write.side_effect = lambda frame: frames.append(np.array(frame))
        with unittest.mock.patch.object(VideoGenerator, 'open_video_writer') as open_writer:
            open_writer.return_value.__enter__.return_value = writer
            VideoGenerator.generate_grid_sensor_video(feeds, grid_shape, self.OUT, fps, video_duration_sec, **kwargs)
        return open_writer, frames

    def test_each_feed_from_its_own_start_at_one_shared_speed(self):
        """ A (4 s from t=100) and C (4 s from t=0) play through; B (2 s from t=5000) ends halfway and holds. """
        a = _feed([10, 20, 30, 40, 50], [100, 101, 102, 103, 104])
        b = _feed([60, 70, 80], [5000, 5001, 5002])
        c = _feed([90, 100, 110, 120, 130], [0, 1, 2, 3, 4])
        open_writer, frames = self.run_grid([a, b, c], (2, 2), fps=2.0, video_duration_sec=4.0,
                                            max_frame_time_margin_sec=0.5)
        open_writer.assert_called_once_with(self.OUT, 2.0, (6, 4))

        # Output times 0, 0.5, ..., 3.5 s; a tie goes to the earlier frame
        expected: List[Tuple[int, int, int]] = [(10, 60, 90), (10, 60, 90), (20, 70, 100), (20, 70, 100),
                                                (30, 80, 110), (30, 80, 110), (40, 80, 120), (40, 80, 120)]
        self.assertEqual(len(frames), len(expected))
        for frame, (va, vb, vc) in zip(frames, expected):
            self.assertEqual(frame.shape, (4, 6, 3))
            np.testing.assert_array_equal(frame[0:2, 0:3], np.full((2, 3, 3), va))
            np.testing.assert_array_equal(frame[0:2, 3:6], np.full((2, 3, 3), vb))
            np.testing.assert_array_equal(frame[2:4, 0:3], np.full((2, 3, 3), vc))
            np.testing.assert_array_equal(frame[2:4, 3:6], np.zeros((2, 3, 3)))

    def test_grid_shape_is_rows_then_columns(self):
        """ (1, 3) lays feeds out left to right, (3, 1) top to bottom. """
        feeds: List[ImageData] = [_feed([v, v], [0, 1]) for v in (10, 20, 30)]
        for grid_shape, size in (((1, 3), (9, 2)), ((3, 1), (3, 6))):
            with self.subTest(grid_shape=grid_shape):
                open_writer, frames = self.run_grid(feeds, grid_shape, fps=1.0, video_duration_sec=1.0)
                open_writer.assert_called_once_with(self.OUT, 1.0, size)
                for i, v in enumerate((10, 20, 30)):
                    tile: np.ndarray = frames[0][:, 3 * i:3 * i + 3] if grid_shape == (1, 3) \
                        else frames[0][2 * i:2 * i + 2, :]
                    np.testing.assert_array_equal(tile, np.full((2, 3, 3), v))

    def test_feeds_are_letterboxed_into_the_largest_feed_by_default(self):
        """ A 2x2 feed beside a 2x4 one keeps its shape, centred with black columns on either side. """
        _, frames = self.run_grid([_feed([50, 50], [0, 1], 2, 4), _feed([200, 200], [0, 1], 2, 2)], (1, 2),
                                  fps=1.0, video_duration_sec=1.0)
        expected_row: List[int] = [50, 50, 50, 50, 0, 200, 200, 0]
        for row in frames[0]:
            np.testing.assert_array_equal(row[:, 0], expected_row)

    def test_a_smaller_tile_size_shrinks_every_feed(self):
        """ tile_size (2, 1) halves both feeds; the square one becomes one pixel at the left of its tile. """
        open_writer, frames = self.run_grid([_feed([50, 50], [0, 1], 2, 4), _feed([200, 200], [0, 1], 2, 2)],
                                            (1, 2), fps=1.0, video_duration_sec=1.0, tile_size=(2, 1))
        open_writer.assert_called_once_with(self.OUT, 1.0, (4, 1))
        np.testing.assert_array_equal(frames[0][0, :, 0], [50, 50, 200, 0])

    def test_rgb_feeds_are_converted_to_bgr(self):
        """ An RGB8 pixel (200, 50, 10) is written as BGR (10, 50, 200). """
        images: np.ndarray = np.zeros((2, 1, 1, 3), dtype=np.uint8)
        images[:] = [200, 50, 10]
        rgb = ImageDataInMemory('cam', [Decimal('0'), Decimal('1')], 1, 1, ImageData.ImageEncoding.RGB8, images)
        _, frames = self.run_grid([rgb], (1, 1), fps=1.0, video_duration_sec=1.0)
        np.testing.assert_array_equal(frames[0][0, 0], [10, 50, 200])

    def test_names_label_only_their_own_tile_with_their_own_text(self):
        """ A name changes only the top of its own tile, and a different name draws differently. """
        def first_frame(names: Optional[List[str]]) -> np.ndarray:
            feeds: List[ImageData] = [_feed([128, 128], [0, 1], 60, 200) for _ in range(2)]
            return self.run_grid(feeds, (1, 2), fps=1.0, video_duration_sec=1.0, names=names)[1][0]
        plain: np.ndarray = first_frame(None)
        np.testing.assert_array_equal(plain, np.full((60, 400, 3), 128))
        labelled: np.ndarray = first_frame(['UGV Run 0', 'UAV Run 1'])
        other: np.ndarray = first_frame(['Robot', 'UAV Run 1'])
        for frame in (labelled, other):
            self.assertTrue(np.any(frame[:35, :200] != 128))
            np.testing.assert_array_equal(frame[35:], plain[35:])
        self.assertTrue(np.any(labelled[:35, :200] != other[:35, :200]))
        np.testing.assert_array_equal(labelled[:, 200:], other[:, 200:])

    def test_a_gap_while_a_feed_is_running_raises(self):
        """ A's frames are 0.5 s from the output times between them, beyond a 0.4 s margin. """
        a = _feed([10, 20, 30, 40, 50], [0, 1, 2, 3, 4])
        with self.assertRaisesRegex(ValueError, r"No source frame within max_frame_time_margin_sec"):
            self.run_grid([a], (1, 1), fps=2.0, video_duration_sec=4.0, max_frame_time_margin_sec=0.4)

    def test_invalid_inputs_raise(self):
        """ No feeds, more feeds than cells, mismatched names, a one-frame feed, or a non-image encoding raise. """
        two: List[ImageData] = [_feed([1, 2], [0, 1]), _feed([3, 4], [0, 1])]
        depth = ImageDataInMemory('cam', [Decimal('0'), Decimal('1')], 1, 1, ImageData.ImageEncoding._16UC1,
                                  np.zeros((2, 1, 1), dtype=np.uint16))
        cases = [([], (1, 1), {}, ValueError), (two, (1, 1), {}, ValueError),
                 (two, (1, 2), {'names': ['a']}, ValueError), ([_feed([1], [0])], (1, 1), {}, ValueError),
                 ([depth], (1, 1), {}, NotImplementedError)]
        for feeds, grid_shape, kwargs, error in cases:
            with self.subTest(n=len(feeds), grid_shape=grid_shape, kwargs=kwargs), self.assertRaises(error):
                self.run_grid(feeds, grid_shape, fps=1.0, video_duration_sec=1.0, **kwargs)


if __name__ == '__main__':
    unittest.main()
