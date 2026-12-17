import getpass
from pathlib import Path
from robotdataprocess.data_loading.DataLoaderSLAM import DataLoaderSLAM

def main():
    dataset_seq = "Scenario5"
    robot_names = ["drone", "robotA", "robotB", "robotC"]
    data_dir = Path('/media') / getpass.getuser() / 'T73'

    for rn in robot_names:
        gt_data = DataLoaderSLAM.load_ground_truth("airmuseum", dataset_seq, data_dir, [rn])[0]
        gt_data.visualize_3D([], [rn], axes_length=1, axes_interval=20)

if __name__ == "__main__":
    main()
