import getpass
from pathlib import Path
from robotdataprocess.data_loading.ConstellationDataLoaderSLAM import ConstellationDataLoaderSLAM
from robotdataprocess.utils.VideoGenerator import VideoGenerator
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / 'results'))
from results_ROMAN import make_viz_config  # noqa: E402

VERSION: str = "V1.7"
RUNS: tuple = ("Go2_Run0", "Go2_Run1", "Thunderstrike_Run0", "Thunderstrike_Run1")
FPS: float = 15.0
VIDEO_DURATION_SEC: float = 60.0
TILE_SIZE: tuple = (848, 480)  # (width, height) of each run's tile; smaller makes a smaller video
MAX_DEPTH_M: float = 6.0


def main():
    """
    Makes two 2x2 videos of Constellation V1.7's four runs, one of their camera feeds and one of their depth feeds
    (millimetres, colored with Turbo up to MAX_DEPTH_M, no depth black), each loaded and cropped to the VICON overlap
    as the evaluation loads them. Every run plays from its own start at one shared speed that fits the longest run
    into VIDEO_DURATION_SEC; shorter runs hold their last frame. Saved to ~/Desktop/robotdataprocess_results/videos/.
    """
    user: str = getpass.getuser()
    dataset_path: Path = ConstellationDataLoaderSLAM.get_path(VERSION, Path('/media') / user / 'T73')
    output_dir: Path = Path('/home') / user / 'Desktop' / 'robotdataprocess_results' / 'videos'
    names: list = [make_viz_config().name_map[run] for run in RUNS]

    # Load each run's camera and depth feeds, coloring depth for video
    rgb_feeds: list = []
    depth_feeds: list = []
    for run in RUNS:
        rgb, depth, _, _ = ConstellationDataLoaderSLAM.load_sensor_streams(str(dataset_path), run, use_lidar=False,
                                                                           use_gt_odom=False, skip_odom=True)
        depth.depth_to_rgb(max_depth=MAX_DEPTH_M, depth_unit_m=0.001)
        rgb_feeds.append(rgb)
        depth_feeds.append(depth)

    # Write one 2x2 video per stream
    for stream, feeds in (("rgb", rgb_feeds), ("depth", depth_feeds)):
        VideoGenerator.generate_grid_sensor_video(feeds, (2, 2), output_dir / f'{VERSION}_{stream}.mp4', FPS,
                                                  VIDEO_DURATION_SEC, tile_size=TILE_SIZE, names=names)


if __name__ == "__main__":
    main()
