import getpass
import numpy as np
import open3d as o3d
from pathlib import Path
from robotdataprocess import CameraData, ImageData, ImageDataOnDisk
from scipy.spatial.transform import Rotation as R
from typing import List, Tuple

def depth_to_cloud(depth: np.ndarray, intrinsic: o3d.camera.PinholeCameraIntrinsic, voxel_size: float,
                   max_depth: float) -> o3d.geometry.PointCloud:
    """
    Back-projects one 16UC1 millimetre depth image into a voxel-downsampled point cloud with normals, in the
    camera optical frame.

    Args:
        depth (np.ndarray): (H, W) uint16 depth in millimetres.
        intrinsic (o3d.camera.PinholeCameraIntrinsic): Intrinsics of the depth image.
        voxel_size (float): Downsampling voxel edge (m); normals use a 4x larger radius.
        max_depth (float): Depth beyond this (m) is dropped.
    Returns:
        o3d.geometry.PointCloud: The cloud.
    """
    cloud = o3d.geometry.PointCloud.create_from_depth_image(o3d.geometry.Image(depth), intrinsic, depth_scale=1000.0,
                                                            depth_trunc=max_depth)
    cloud = cloud.voxel_down_sample(voxel_size)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 4, max_nn=30))
    return cloud

def track_depth_icp(depth_data: ImageDataOnDisk, intrinsic: o3d.camera.PinholeCameraIntrinsic, voxel_size: float,
                    max_depth: float) -> List[np.ndarray]:
    """
    Frame-to-keyframe point-to-plane ICP odometry over a depth stream, needing no colour or IMU. Each frame is
    registered coarse to fine against the latest keyframe from a constant-velocity guess, keeping that guess when ICP
    overlaps too little. A frame becomes the keyframe once 0.3 m or 10 deg from the last one, or on weak overlap.

    Args:
        depth_data (ImageDataOnDisk): 16UC1 millimetre depth images.
        intrinsic (o3d.camera.PinholeCameraIntrinsic): Intrinsics of the depth images.
        voxel_size (float): Downsampling voxel edge (m); ICP correspondence distances are 6, 3 and 1.5 times it.
        max_depth (float): Depth beyond this (m) is dropped.
    Returns:
        List[np.ndarray]: 4x4 pose of each frame's optical frame in the first frame's.
    """
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50)
    T_w = np.eye(4)
    T_kf = np.eye(4)
    T_vel = np.eye(4)
    keyframe = depth_to_cloud(depth_data.images[0], intrinsic, voxel_size, max_depth)
    poses: List[np.ndarray] = [T_w.copy()]
    num_fails = 0
    for i in range(1, depth_data.len()):
        cloud = depth_to_cloud(depth_data.images[i], intrinsic, voxel_size, max_depth)
        if len(cloud.points) < 200:
            num_fails += 1
            poses.append(T_w.copy())
            continue

        T_kf_to_cur = np.linalg.inv(T_kf) @ T_w @ T_vel
        fitness = 0.0
        for max_dist in (voxel_size * 6, voxel_size * 3, voxel_size * 1.5):
            reg = o3d.pipelines.registration.registration_icp(
                cloud, keyframe, max_dist, T_kf_to_cur,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(), criteria)
            T_kf_to_cur = reg.transformation
            fitness = reg.fitness

        if fitness < 0.3:
            num_fails += 1
            T_new = T_w @ T_vel
        else:
            T_new = T_kf @ T_kf_to_cur
        T_vel = np.linalg.inv(T_w) @ T_new
        T_w = T_new
        poses.append(T_w.copy())

        T_kf_to_cur = np.linalg.inv(T_kf) @ T_w
        angle_deg = np.degrees(np.arccos(np.clip((np.trace(T_kf_to_cur[:3, :3]) - 1) / 2, -1, 1)))
        if np.linalg.norm(T_kf_to_cur[:3, 3]) > 0.3 or angle_deg > 10.0 or fitness < 0.6:
            keyframe = cloud
            T_kf = T_w.copy()
        if i % 200 == 0:
            print(f"frame {i}/{depth_data.len()}: fitness {fitness:.2f}, fails {num_fails}", flush=True)

    print(f"ICP kept the constant-velocity guess on {num_fails} of {depth_data.len()} frames")
    return poses

def gravity_align(poses: List[np.ndarray]) -> List[np.ndarray]:
    """
    Rotates the poses' world frame to be z-up, taking up as the trajectory's thinnest axis (a hand-carried or hovering
    camera keeps roughly constant height), signed to agree with the camera's mean up (optical -y).

    Args:
        poses (List[np.ndarray]): 4x4 optical frame poses.
    Returns:
        List[np.ndarray]: The poses in the z-up world.
    """
    positions = np.array([T[:3, 3] for T in poses])
    _, eigvecs = np.linalg.eigh(np.cov((positions - positions.mean(axis=0)).T))
    up = eigvecs[:, 0]
    camera_up = np.mean([-T[:3, 1] for T in poses], axis=0)
    if up @ camera_up < 0:
        up = -up

    axis = np.cross(up, np.array([0.0, 0.0, 1.0]))
    T_up = np.eye(4)
    T_up[:3, :3] = R.from_rotvec(axis / np.linalg.norm(axis) * np.arctan2(np.linalg.norm(axis), up[2])).as_matrix()
    print(f"Up in the first camera frame: {up}")
    return [T_up @ T for T in poses]

def load_depth(bag_path: Path, robot_name: str) -> Tuple[ImageDataOnDisk, o3d.camera.PinholeCameraIntrinsic]:
    """
    Loads a robot's depth stream and its intrinsics, scaled from the colour camera_info as depth is aligned to colour.

    Args:
        bag_path (Path): The robot's ROS2 bag.
        robot_name (str): Robot name, e.g. "Thunderstrike".
    Returns:
        Tuple[ImageDataOnDisk, o3d.camera.PinholeCameraIntrinsic]: ``(depth_data, intrinsic)``.
    """
    cam_info = CameraData.from_ros2_bag(bag_path, '/' + robot_name + '/camera_info')
    depth_data = ImageDataOnDisk.from_ros2_bag(bag_path, '/' + robot_name + '/depth')
    assert depth_data.encoding == ImageData.ImageEncoding._16UC1

    K = np.asarray(cam_info.K).reshape(3, 3)
    sx = depth_data.width / cam_info.width
    sy = depth_data.height / cam_info.height
    intrinsic = o3d.camera.PinholeCameraIntrinsic(depth_data.width, depth_data.height, K[0, 0] * sx, K[1, 1] * sy,
                                                  K[0, 2] * sx, K[1, 2] * sy)
    return depth_data, intrinsic

def main():
    robot_name = "Thunderstrike"
    dataset_version = "V1.1"
    voxel_size = 0.05
    max_depth = 6.0

    dataset_path = Path('/home') / getpass.getuser() / 'data' / 'TechTower_Dataset' / dataset_version
    depth_data, intrinsic = load_depth(dataset_path / 'data' / robot_name, robot_name)
    poses = gravity_align(track_depth_icp(depth_data, intrinsic, voxel_size, max_depth))

    # TUM file of colour optical frame poses (depth is aligned to colour), as MeronomyGraph's TechTower loader reads it
    output_path = dataset_path / 'results' / 'DepthICP' / robot_name / (dataset_version + '.txt')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        for t, T in zip(depth_data.timestamps, poses):
            q = R.from_matrix(T[:3, :3]).as_quat()
            f.write(f"{t} {T[0, 3]:.6f} {T[1, 3]:.6f} {T[2, 3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")
    print("Saved", output_path)

if __name__ == "__main__":
    main()
