import numpy as np
import os
from pathlib import Path
from robotdataprocess.utils.VideoGenerator import VideoGenerator
import subprocess
import tempfile
from typing import List
import unittest
from unittest import mock


def _make_ffmpeg_process(lines: List[str], stderr_text: str, returncode: int) -> mock.MagicMock:
    """ Builds a fake Popen object usable as a context manager, streaming the given stdout lines. """
    process = mock.MagicMock()
    process.__enter__.return_value = process
    process.__exit__.return_value = False
    process.stdout = iter(lines)
    process.stderr.read.return_value = stderr_text
    process.returncode = returncode
    return process


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestReencodeToH264Lock(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.video_path: Path = Path(self.tmp_dir.name) / 'video.mp4'
        self.video_path.write_bytes(b'original')
        self.temp_path: Path = Path(self.tmp_dir.name) / 'video.tmp_h264.mp4'

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_ffprobe_missing_raises(self):
        """ Test FileNotFoundError from ffprobe becomes a RuntimeError naming ffprobe; ffmpeg is never started. """
        with mock.patch('subprocess.run', side_effect=FileNotFoundError('ffprobe')), \
             mock.patch('subprocess.Popen') as popen:
            with self.assertRaisesRegex(RuntimeError, "ffprobe is required"):
                VideoGenerator.reencode_to_h264(self.video_path)
        popen.assert_not_called()
        self.assertEqual(self.video_path.read_bytes(), b'original')

    def test_ffprobe_failure_raises_with_stderr(self):
        """ Test a failing ffprobe call raises RuntimeError carrying the path and ffprobe's stderr. """
        error = subprocess.CalledProcessError(1, ['ffprobe'], stderr='bad header')
        with mock.patch('subprocess.run', side_effect=error):
            with self.assertRaises(RuntimeError) as ctx:
                VideoGenerator.reencode_to_h264(str(self.video_path))
        self.assertEqual(str(ctx.exception), f"ffprobe failed to read the duration of {self.video_path}:\nbad header")

    def test_ffmpeg_missing_raises(self):
        """ Test FileNotFoundError from Popen becomes a RuntimeError naming ffmpeg. """
        probe = mock.MagicMock(stdout='2.0\n')
        with mock.patch('subprocess.run', return_value=probe), \
             mock.patch('subprocess.Popen', side_effect=FileNotFoundError('ffmpeg')):
            with self.assertRaisesRegex(RuntimeError, "ffmpeg is required"):
                VideoGenerator.reencode_to_h264(self.video_path)

    def test_success_replaces_file_and_tracks_progress(self):
        """ Test exact commands, progress updates clamped to the duration, and the temp file replacing the input. """
        probe = mock.MagicMock(stdout=' 2.004\n')
        lines = ["frame=1\n", "out_time_ms=500000\n", "progress=continue\n", "out_time_ms=1500000\n",
                 "out_time_ms=99000000\n", "\n"]
        process = _make_ffmpeg_process(lines, '', 0)

        # Simulate ffmpeg writing its output file when started
        def start_ffmpeg(*args, **kwargs):
            self.temp_path.write_bytes(b'h264')
            return process

        with mock.patch('subprocess.run', return_value=probe) as run, \
             mock.patch('subprocess.Popen', side_effect=start_ffmpeg) as popen, \
             mock.patch('robotdataprocess.utils.VideoGenerator.tqdm.tqdm') as tqdm_cls:
            VideoGenerator.reencode_to_h264(self.video_path)

        run.assert_called_once_with(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                     "-of", "default=noprint_wrappers=1:nokey=1", str(self.video_path)],
                                    check=True, capture_output=True, text=True)
        popen.assert_called_once_with(["ffmpeg", "-y", "-i", str(self.video_path), "-c:v", "libx264", "-pix_fmt",
                                       "yuv420p", "-progress", "pipe:1", "-nostats", str(self.temp_path)],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(tqdm_cls.call_args.kwargs['total'], 2.0)
        updates: List[float] = [c.args[0] for c in tqdm_cls.return_value.update.call_args_list]
        np.testing.assert_allclose(updates, [0.5, 1.0, 0.504], rtol=0, atol=1e-12)
        tqdm_cls.return_value.close.assert_called_once()
        self.assertEqual(self.video_path.read_bytes(), b'h264')
        self.assertFalse(self.temp_path.exists())

    def test_ffmpeg_nonzero_exit_raises(self):
        """ Test a nonzero ffmpeg exit raises with its stderr and leaves the original file untouched. """
        probe = mock.MagicMock(stdout='1.0')
        process = _make_ffmpeg_process(["out_time_ms=250000\n"], 'encoder exploded', 1)
        with mock.patch('subprocess.run', return_value=probe), \
             mock.patch('subprocess.Popen', return_value=process):
            with self.assertRaises(RuntimeError) as ctx:
                VideoGenerator.reencode_to_h264(self.video_path)
        self.assertEqual(str(ctx.exception),
                         f"ffmpeg failed to re-encode {self.video_path} to H.264:\nencoder exploded")
        self.assertEqual(self.video_path.read_bytes(), b'original')


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestOpenVideoWriterLock(unittest.TestCase):

    def test_exception_releases_and_deletes_temp(self):
        """ Test an exception inside the block deletes the raw temp file, skips re-encoding, and propagates. """
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / 'nested' / 'out.mp4'
            temp_path = Path(tmp_dir) / 'nested' / 'out.tmp_raw.mp4'
            with mock.patch.object(VideoGenerator, 'reencode_to_h264') as reencode:
                with self.assertRaisesRegex(KeyError, 'boom'):
                    with VideoGenerator.open_video_writer(output_path, 5.0, (16, 8)) as writer:
                        self.assertTrue(writer.isOpened())
                        writer.write(np.zeros((8, 16, 3), dtype=np.uint8))
                        raise KeyError('boom')
            reencode.assert_not_called()
            self.assertFalse(temp_path.exists())
            self.assertFalse(output_path.exists())

    def test_success_reencodes_then_moves(self):
        """ Test a clean exit re-encodes the raw temp file and moves it to output_path (creating parents). """
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / 'a' / 'b' / 'out.mp4'
            temp_path = Path(tmp_dir) / 'a' / 'b' / 'out.tmp_raw.mp4'
            with mock.patch.object(VideoGenerator, 'reencode_to_h264') as reencode:
                with VideoGenerator.open_video_writer(str(output_path), 5.0, (16, 8)) as writer:
                    for value in [0, 128]:
                        writer.write(np.full((8, 16, 3), value, dtype=np.uint8))
                reencode.assert_called_once_with(temp_path)
            self.assertTrue(output_path.exists())
            self.assertGreater(output_path.stat().st_size, 0)
            self.assertFalse(temp_path.exists())


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestBlendHelpersLock(unittest.TestCase):

    def test_blend_additive_layer_exact_and_clipped(self):
        """ Test additive blending adds color * alpha per pixel and clips at 255 (hand-computed). """
        frame = np.array([[[10, 20, 250], [0, 0, 0]]], dtype=np.uint8)
        alpha = np.array([[0.5, 0.0]], dtype=np.float32)
        result = VideoGenerator._blend_additive_layer(frame, alpha, (100, 50, 20))
        np.testing.assert_array_equal(result, np.array([[[60, 45, 255], [0, 0, 0]]], dtype=np.uint8))
        self.assertEqual(result.dtype, np.uint8)

    def test_blend_lighten_layer_partial_alpha(self):
        """ Test lighten blend at alpha 0.5 towards (100,50,0) lightened 40% -> (162,132,102), truncated. """
        frame = np.array([[[0, 0, 0]]], dtype=np.uint8)
        alpha = np.array([[0.5]], dtype=np.float32)
        result = VideoGenerator._blend_lighten_layer(frame, alpha, (100, 50, 0))
        np.testing.assert_array_equal(result, np.array([[[81, 66, 51]]], dtype=np.uint8))

    def test_perceived_luminance_weights(self):
        """ Test the BGR order of the luminance weights (blue 0.114, red 0.299). """
        self.assertAlmostEqual(VideoGenerator._perceived_luminance((100, 0, 0)), 11.4, places=12)
        self.assertAlmostEqual(VideoGenerator._perceived_luminance((0, 0, 100)), 29.9, places=12)
        self.assertAlmostEqual(VideoGenerator._perceived_luminance((0, 100, 0)), 58.7, places=12)

    def test_black_dot_uses_unit_glow_scale(self):
        """ Test a zero-luminance color takes the scale=1.0 branch: no glow, only the black dot. """
        frame = np.full((21, 21, 3), 200, dtype=np.uint8)
        result = VideoGenerator._draw_glow_dot(frame, np.array([10.0, 10.0]), (0, 0, 0), 2.0, 6.0)
        np.testing.assert_array_equal(result[10, 10], [0, 0, 0])
        np.testing.assert_array_equal(result[10, 16], [200, 200, 200])
        np.testing.assert_array_equal(result[0, 0], [200, 200, 200])


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestComputeFrameTimesLock(unittest.TestCase):

    def test_rounding_and_minimum_frames(self):
        """ Test frame count rounding (2.6 -> 3, 2.5 -> 2 banker's) and the 2-frame minimum. """
        gen = VideoGenerator(np.zeros((4, 4, 3), dtype=np.uint8), fps=10, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        np.testing.assert_array_equal(gen.compute_frame_times([(3.0, 4.0), (1.0, 2.0)], 0.26), [1.0, 2.5, 4.0])
        np.testing.assert_array_equal(gen.compute_frame_times([(1.0, 4.0)], 0.25), [1.0, 4.0])
        np.testing.assert_array_equal(gen.compute_frame_times([(1.0, 4.0)], 0.01), [1.0, 4.0])
        with self.assertRaises(ValueError):
            gen.compute_frame_times([(2.0, 2.0)], 1.0)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestSmallHelpersLock(unittest.TestCase):

    def test_interpolate_keeps_both_endpoints(self):
        """ Test frame times exactly at the first and last timestamps are interpolated, not NaN. """
        ts = np.array([1.0, 3.0])
        xy = np.array([[2.0, -4.0], [6.0, 8.0]])
        result = VideoGenerator._interpolate_xy_at_times(ts, xy, np.array([0.5, 1.0, 2.0, 3.0, 3.5]))
        np.testing.assert_array_equal(result, [[np.nan, np.nan], [2.0, -4.0], [4.0, 2.0], [6.0, 8.0],
                                               [np.nan, np.nan]])

    def test_cvt_to_pixel_tuple_rounds_x_and_y(self):
        """ Test both coordinates are rounded (2.6 -> 3 for x, 2.4 -> 2 for y), not truncated. """
        self.assertEqual(VideoGenerator._cvt_to_pixel_tuple(np.array([2.6, 2.4])), (3, 2))
        self.assertEqual(VideoGenerator._cvt_to_pixel_tuple(np.array([-0.6, 7.5])), (-1, 8))

    def test_small_glow_still_blurred(self):
        """ Test a 1 px glow is blurred with the minimum 3x3 kernel (golden), spreading 2 px from the center. """
        frame = np.zeros((7, 7, 3), dtype=np.uint8)
        result = VideoGenerator._draw_glow_dot(frame, np.array([3.0, 3.0]), (0, 0, 255), 1.0, 1.0)
        expected_red = [[0, 0, 0, 0, 0, 0, 0], [0, 0, 18, 37, 18, 0, 0], [0, 18, 136, 255, 140, 18, 0],
                        [0, 96, 255, 255, 255, 98, 0], [0, 22, 142, 255, 142, 22, 0], [0, 0, 22, 37, 22, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0]]
        np.testing.assert_array_equal(result[:, :, 2], expected_red)
        np.testing.assert_array_equal(result[:, :, :2], np.zeros((7, 7, 2), dtype=np.uint8))
        self.assertGreater(result[1, 3, 2], 0)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestGenerateSaveLock(unittest.TestCase):

    def _generate_frames(self, names, title) -> List[np.ndarray]:
        """ Runs generate() on two robots with the writer and re-encode mocked, returning the written frames. """
        background = np.full((60, 300, 3), 200, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / 'out.mp4'
            gen = VideoGenerator(background, fps=5, xlim=(0.0, 9.0), ylim=(0.0, 6.0), save_path=str(output_path))
            fake_writer = mock.MagicMock()
            fake_writer.isOpened.return_value = True

            # The mocked writer creates no file, so the mocked re-encode creates the temp file it would leave behind
            def fake_reencode(path: Path) -> None:
                Path(path).write_bytes(b'video')

            with mock.patch('robotdataprocess.utils.VideoGenerator.cv2.VideoWriter', return_value=fake_writer) as vw, \
                 mock.patch.object(VideoGenerator, 'reencode_to_h264', side_effect=fake_reencode), \
                 mock.patch('robotdataprocess.utils.VideoGenerator.cv2.destroyAllWindows') as destroy:
                gen.generate_traj_video_overlaid_on_env(
                    [np.array([0.0, 2.0]), np.array([0.5, 1.5])],
                    [np.array([[5.0, 1.0], [8.5, 1.0]]), np.array([[6.0, 4.0], [6.0, 4.0]])],
                    [(255, 0, 0), (0, 255, 0)], video_duration_sec=1.0, names=names, title=title)

            self.assertEqual(vw.call_args.args[2:], (5, (300, 60)))
            fake_writer.release.assert_called_once()
            destroy.assert_not_called()
            self.assertEqual(output_path.read_bytes(), b'video')
        frames: List[np.ndarray] = []
        for c in fake_writer.write.call_args_list:
            frames.append(c.args[0])
        return frames

    def test_trajectory_pixels(self):
        """ Test the dot follows robot 1 (cols 167 -> 283 on row 50) and leaves a lightened trail behind it. """
        frames = self._generate_frames(None, None)
        self.assertEqual(len(frames), 5)

        # Frame times 0, 0.5, 1, 1.5, 2 put robot 1 at cols 167, 196, 225, 254, 283
        expected_cols = [167, 196, 225, 254, 283]
        for frame, col in zip(frames, expected_cols):
            np.testing.assert_array_equal(frame[50, col], [255, 0, 0])

        # Robot 2 only appears once its own time range starts at t=0.5 (frame 1)
        self.assertGreater(int(frames[0][20, 200, 1]), 0)
        np.testing.assert_array_equal(frames[1][20, 200], [0, 255, 0])

        # Col 225 was last stamped in frame 3, so its fade alpha is 0.8 after one decay: 102 * 0.8 -> 81
        last = frames[-1]
        np.testing.assert_array_equal(last[50, 225], [255, 81, 81])
        np.testing.assert_array_equal(last[50, 270], [255, 102, 102])
        np.testing.assert_array_equal(last[50, 170], [255, 52, 52])
        np.testing.assert_array_equal(last[5, 290], [200, 200, 200])

    def test_legend_and_title_positions(self):
        """ Test legend circles at rows 25 and 50 (25 px apart) and the title starting at x = 300 // 2 - 100. """
        frames = self._generate_frames(['R1', 'R2'], 'T')
        first = frames[0]
        np.testing.assert_array_equal(first[25, 20], [255, 0, 0])
        np.testing.assert_array_equal(first[50, 20], [0, 255, 0])
        np.testing.assert_array_equal(first[58, 20], [200, 200, 200])
        self.assertTrue(np.any(first[15:32, 50:70] < 100))

        # Without names or title, the same regions keep the background, and the title only changed cols 45-74
        plain = self._generate_frames(None, None)[0]
        title_only = self._generate_frames(['R1', 'R2'], None)[0]
        changed_rows, changed_cols = np.nonzero(np.any(first != title_only, axis=2))
        self.assertGreater(len(changed_cols), 0)
        self.assertGreaterEqual(int(changed_cols.min()), 45)
        self.assertLess(int(changed_cols.max()), 75)
        self.assertGreaterEqual(int(changed_rows.min()), 10)
        self.assertLess(int(changed_rows.max()), 35)
        np.testing.assert_array_equal(plain[15:32, 50:70], np.full((17, 20, 3), 200, dtype=np.uint8))
        np.testing.assert_array_equal(plain[25, 20], [200, 200, 200])
        np.testing.assert_array_equal(plain[50, 20], [200, 200, 200])

    def test_positions_length_mismatch_raises(self):
        """ Test two timestamp arrays with only one position array raise ValueError. """
        gen = VideoGenerator(np.zeros((10, 10, 3), dtype=np.uint8), fps=5, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        with self.assertRaisesRegex(ValueError, "must be equal"):
            gen.generate_traj_video_overlaid_on_env([np.array([0.0, 1.0]), np.array([0.0, 1.0])],
                                                    [np.array([[0.0, 0.0], [1.0, 1.0]])],
                                                    [(1, 2, 3), (4, 5, 6)], video_duration_sec=1.0)

    def test_live_playback_wait_delay(self):
        """ Test live playback waits round(1000 / fps) ms per frame (333 at 3 fps). """
        gen = VideoGenerator(np.zeros((10, 10, 3), dtype=np.uint8), fps=3, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        with mock.patch('robotdataprocess.utils.VideoGenerator.cv2.waitKey', return_value=-1) as wait_key, \
             mock.patch('robotdataprocess.utils.VideoGenerator.cv2.imshow') as imshow, \
             mock.patch('robotdataprocess.utils.VideoGenerator.cv2.destroyAllWindows'):
            gen.generate_traj_video_overlaid_on_env([np.array([0.0, 1.0])], [np.array([[0.0, 0.0], [1.0, 1.0]])],
                                                    [(1, 2, 3)], video_duration_sec=1.0)
        self.assertEqual(imshow.call_count, 3)
        self.assertEqual(wait_key.call_args_list, [mock.call(333)] * 3)


if __name__ == '__main__':
    unittest.main()
