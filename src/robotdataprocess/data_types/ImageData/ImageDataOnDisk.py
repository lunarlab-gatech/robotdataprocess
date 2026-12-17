from __future__ import annotations
from ...utils.conversion_utils import col_to_dec_arr
from ..CameraData import CameraData
from .ImageData import ImageData
from ..SequentialData.SequentialData import SequentialData
import cv2
import copy
from decimal import Decimal
import numpy as np
import os
from pathlib import Path
from PIL import Image
from ...ros.Ros2BagWrapper import Ros2BagWrapper
from rosbags.rosbag1 import Reader as Reader1
from rosbags.rosbag2 import Reader as Reader2
from rosbags.typesys import Stores, get_typestore
import struct
import tqdm
from typeguard import typechecked
from typing import Any, Tuple, Type, Union, List, Callable

class LazyImageArray:
    """A read-only array-like interface that loads PNG images from disk on demand."""
    
    container: 'ImageDataOnDisk'
    image_paths: List[Path]
    transformations: List[Callable]

    def __init__(self, container: 'ImageDataOnDisk', image_paths: List[Path], transformations: Union[List[Callable], None] = None):
        self.container = container
        self.image_paths = image_paths
        self.transformations = copy.deepcopy(transformations) if transformations else []

    def __getitem__(self, idx) -> np.ndarray:
        # Handle boolean masking (used by the crop_data function)
        if isinstance(idx, np.ndarray) and idx.dtype == bool:
            new_paths = [p for p, keep in zip(self.image_paths, idx) if keep]
            return self.__class__(self.container, new_paths, self.transformations)

        # Handle slicing (e.g., images[0:10])
        if isinstance(idx, slice):
            return self.__class__(self.container, self.image_paths[idx], self.transformations)

        # Handle single integer indexing (loading the actual image)
        path: Path = Path(self.image_paths[idx])
        if path.suffix == '.npy':
            image = np.load(str(path), 'r')
        elif path.suffix == '.png':
            image = np.array(Image.open(str(path)), dtype=self.dtype)
        else: 
            raise NotImplementedError(f"Unsupported file format {path.suffix} in LazyImageArray!")

        # Apply transformations
        for transform in self.transformations:
            image = transform(image)
        
        return image

    def __setitem__(self, idx, value):
        raise RuntimeError("This LazyPNGArray is read-only; writes are forbidden.")

    def __len__(self):
        return len(self.image_paths)

    @property
    def shape(self):
        _, channels = ImageData.ImageEncoding.to_dtype_and_channels(self.container.encoding)
        if channels == 1:
            return (len(self), self.container.height, self.container.width)
        else:
            return (len(self), self.container.height, self.container.width, 3)

    @property
    def dtype(self):
        dtype_val, _ = ImageData.ImageEncoding.to_dtype_and_channels(self.container.encoding)
        return dtype_val

class BagLazyImageArray:
    """
    A read-only array-like interface that loads images from a ROS1 or ROS2 bag on demand.

    Header-stamp timestamps are held in memory alongside ``bag_path`` and a
    ``header_to_rec_ns`` dict that maps each header-stamp (integer
    nanoseconds) to its bag recording time (integer nanoseconds).  On access,
    the recording time is used with ``reader.messages(start=rec_ns,
    stop=rec_ns+1)`` to seek directly to the right position; the retrieved
    message's header stamp is then verified against the target before
    returning. ``reader_cls`` (``Reader1`` or ``Reader2``) and ``deserialize``
    (the typestore's ``deserialize_ros1`` or ``deserialize_cdr``) select the
    bag format.

    A reader is opened lazily (on first access) and cached per
    ``os.getpid()``, rather than being opened once and shared. This is
    required for safety under ``multiprocessing.Process`` forking: sibling
    worker processes forked from the same parent would otherwise inherit the
    same open file description (and its shared kernel-level read offset) from
    a reader that was already open in the parent before the fork, so an
    unsynchronized seek+read in one process could land between another's seek
    and read. Caching by pid means each process transparently opens (and
    keeps) its own independent reader/file-descriptor the first time it
    accesses this array, instead of reusing whatever reader object it
    inherited from its parent at fork time.
    """

    container: 'ImageDataOnDisk'
    bag_path: Path
    conn_id: int
    timestamps: List[Decimal]
    _header_to_rec_ns: dict  # {header_stamp_ns (int): recording_time_ns (int)}
    msgtype: str
    reader_cls: Union[Type[Reader1], Type[Reader2]]
    deserialize: Callable  # rosbags Typestore.deserialize_ros1 or Typestore.deserialize_cdr
    transformations: List[Callable]
    _reader: Union[Reader1, Reader2, None]
    _reader_pid: Union[int, None]

    def __init__(self, container: 'ImageDataOnDisk', bag_path: Union[Path, str], conn_id: int,
                 timestamps: List[Decimal], header_to_rec_ns: dict, msgtype: str,
                 reader_cls: Union[Type[Reader1], Type[Reader2]], deserialize: Callable,
                 transformations: Union[List[Callable], None] = None) -> None:
        self.container = container
        self.bag_path = Path(bag_path)
        self.conn_id = conn_id
        self.timestamps = timestamps
        self._header_to_rec_ns = header_to_rec_ns
        self.msgtype = msgtype
        self.reader_cls = reader_cls
        self.deserialize = deserialize
        self.transformations = copy.deepcopy(transformations) if transformations else []
        self._reader = None
        self._reader_pid = None

    def get_reader(self) -> Union[Reader1, Reader2]:
        """
        The reader open in the *current* process. Opens a fresh reader
        (its own independent file descriptor) the first time this is
        accessed in a given process, or again if the process's pid has
        changed since the cached reader was opened (i.e. we're now running in
        a forked child that inherited a parent's reader object but must not
        reuse its file descriptor). The stale inherited reader, if any, is
        simply dropped rather than closed, since closing it would close the
        underlying file description that the parent (or a sibling process)
        may still be using.
        """
        pid = os.getpid()
        if self._reader is None or self._reader_pid != pid:
            self._reader = self.reader_cls(self.bag_path)
            self._reader.open()
            self._reader_pid = pid
        return self._reader

    def close(self) -> None:
        """ Closes the reader open in the current process, if any. """
        if self._reader is not None and self._reader_pid == os.getpid():
            self._reader.close()
        self._reader = None
        self._reader_pid = None

    def __getitem__(self, idx: Union[int, slice, np.ndarray]) -> Union[np.ndarray, 'BagLazyImageArray']:
        if isinstance(idx, np.ndarray) and idx.dtype == bool:
            new_ts: List[Decimal] = [t for t, keep in zip(self.timestamps, idx) if keep]
            return BagLazyImageArray(self.container, self.bag_path, self.conn_id,
                                     new_ts, self._header_to_rec_ns, self.msgtype,
                                     self.reader_cls, self.deserialize, self.transformations)

        if isinstance(idx, slice):
            return BagLazyImageArray(self.container, self.bag_path, self.conn_id,
                                     self.timestamps[idx], self._header_to_rec_ns, self.msgtype,
                                     self.reader_cls, self.deserialize, self.transformations)

        target_ns: int = int(self.timestamps[idx] * Decimal('1e9'))
        rec_ns: int = self._header_to_rec_ns[target_ns]
        reader = self.get_reader()
        conns = [c for c in reader.connections if c.id == self.conn_id]
        for _, _, rawdata in reader.messages(connections=conns, start=rec_ns, stop=rec_ns + 1):
            msg = self.deserialize(rawdata, self.msgtype)
            if msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec != target_ns:
                continue
            if self.msgtype == ImageData._COMPRESSED_MSGTYPE:
                image, _ = ImageData._decode_compressed_image_msg(msg)
            else:
                wire_encoding = ImageData.ImageEncoding.from_ros2_str(msg.encoding)
                image = ImageData.decode_image_msg(
                    msg, wire_encoding, msg.height, msg.width).copy()
            for transform in self.transformations:
                image = transform(image)
            return image

        raise RuntimeError(f"No message at timestamp {self.timestamps[idx]} found in bag.")

    def __setitem__(self, idx: Any, value: Any) -> None:
        raise RuntimeError("This BagLazyImageArray is read-only; writes are forbidden.")

    def __len__(self) -> int:
        return len(self.timestamps)

    @property
    def shape(self) -> Tuple[int, ...]:
        _, channels = ImageData.ImageEncoding.to_dtype_and_channels(self.container.encoding)
        if channels == 1:
            return (len(self), self.container.height, self.container.width)
        return (len(self), self.container.height, self.container.width, channels)

    @property
    def dtype(self) -> np.dtype:
        dtype_val, _ = ImageData.ImageEncoding.to_dtype_and_channels(self.container.encoding)
        return dtype_val


@typechecked
class ImageDataOnDisk(ImageData):
    """
    Image data loaded lazily from disk, reading each image only when accessed.
    Uses a ``LazyImageArray`` that loads PNG or ``.npy`` files on demand,
    keeping memory usage low for large image sequences. Supports loading from
    ``.png`` and ``.npy`` folders where filenames encode timestamps.
    """
        
    images: Union[LazyImageArray, BagLazyImageArray] # Not initalized here, but put here for visual code highlighting

    def __init__(self, frame_id: str, timestamps: Union[np.ndarray, list], height: int, width: int,
                 encoding: ImageData.ImageEncoding, image_paths: List[Path],
                 transformations: Union[List[Callable], None] = None):

        super().__init__(frame_id, timestamps, height, width, encoding, None)
        transformations_copy = copy.deepcopy(transformations) if transformations else []
        self.images = LazyImageArray(self, image_paths, transformations_copy)

    def __del__(self) -> None:
        if isinstance(self.images, BagLazyImageArray):
            self.images.close()

    def _invalidate_cache(self):
        """ Hook for subclasses to clear cached data after mutations. ImageDataOnDisk adds no caches of its own. """
        super()._invalidate_cache()

    # =========================================================================
    # ====================== Encoding Transformations =========================
    # =========================================================================

    def to_encoding(self, encoding: ImageData.ImageEncoding):
        """
        Swap the encoding of the image data.
        Currently supports RGB8 -> BGR8, Mono8 -> BGR8, and Mono8 -> RGB8.

        Args:
            encoding: The target encoding to convert to.

        Raises:
            NotImplementedError: If the conversion between the current and
                target encoding is not supported.
        """
        if encoding == self.encoding: return
        conversion = ImageData.ImageEncoding.get_encoding_conversion(self.encoding, encoding)
        self.images.transformations.append(conversion)
        self.encoding = encoding

    def depth_to_rgb(self, max_depth: Union[float, None] = None, color_map: Union[int, None] = cv2.COLORMAP_TURBO,
                      reverse: bool = False, depth_unit_m: float = 1.0) -> None:
        """
        Colorizes _32FC1 or _16UC1 depth imagery into a Mono8 or RGB8 visualization.
        Depth, converted to metres with depth_unit_m, is linearly normalized from
        [0, max_depth] to [0, 255]; depths at or above max_depth, and pixels with no
        depth (0), are treated as invalid and rendered black. Sets self.encoding to
        Mono8 if color_map is None, else RGB8.

        Args:
            max_depth: Depth (m) mapped to the top of the visualization range.
                Depths at or above this are rendered black. If None, each
                frame is normalized by its own maximum depth instead of a
                fixed value, and only pixels with no depth are marked invalid.
            color_map: OpenCV colormap to apply (e.g. cv2.COLORMAP_TURBO).
                If None, outputs raw normalized grayscale instead.
            reverse: If True, inverts the normalized depth before applying
                color_map (or before outputting grayscale if color_map is
                None), so near depth renders at the opposite end of the
                colormap/grayscale range. Invalid pixels are still rendered
                black.
            depth_unit_m: Metres per stored depth value, whatever the encoding (e.g. 0.001 for millimetres).

        Raises:
            NotImplementedError: If self.encoding is neither _32FC1 nor _16UC1.
            ValueError: If max_depth is given and isn't positive, or depth_unit_m isn't positive.
        """
        if self.encoding not in (ImageData.ImageEncoding._32FC1, ImageData.ImageEncoding._16UC1):
            raise NotImplementedError(f"depth_to_rgb only supports _32FC1 or _16UC1 input, not {self.encoding}")
        if max_depth is not None and max_depth <= 0:
            raise ValueError(f"max_depth must be positive, got {max_depth}")
        if depth_unit_m <= 0:
            raise ValueError(f"depth_unit_m must be positive, got {depth_unit_m}")

        def _convert(stored: np.ndarray, max_depth=max_depth, color_map=color_map, reverse=reverse,
                     depth_unit_m=depth_unit_m) -> np.ndarray:
            depth: np.ndarray = stored * depth_unit_m
            if max_depth is not None:
                frame_max_depth = max_depth
                invalid_mask = (depth >= max_depth) | (stored == 0)
            else:
                frame_max_depth = depth.max()
                invalid_mask = stored == 0

            vis = ((depth / frame_max_depth).clip(0, 1) * 255).astype(np.uint8)
            if reverse:
                vis = 255 - vis
            if color_map is not None:
                vis = cv2.applyColorMap(vis, color_map)[..., ::-1]
            vis[invalid_mask] = 0
            return vis

        self.images.transformations.append(_convert)
        self.encoding = ImageData.ImageEncoding.Mono8 if color_map is None else ImageData.ImageEncoding.RGB8

    # =========================================================================
    # =========================== Manipulation Methods =========================
    # =========================================================================

    def resize(self, new_height: int, new_width: int) -> None:
        """
        Resize every image to (new_height, new_width) using nearest-neighbor
        interpolation.

        The resize is applied lazily via the transformation pipeline, so no
        images are read from disk until accessed.

        Args:
            new_height: Target height in pixels. Must be > 0.
            new_width: Target width in pixels. Must be > 0.

        Raises:
            ValueError: If new_height or new_width is not positive.
        """
        if new_height <= 0 or new_width <= 0:
            raise ValueError(f"new_height and new_width must be positive, got ({new_height}, {new_width})")

        def _resize(image: np.ndarray, new_width=new_width, new_height=new_height) -> np.ndarray:
            return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_NEAREST)

        self.images.transformations.append(_resize)
        self.width = new_width
        self.height = new_height

    def set_above_threshold_to_zero(self, threshold: float) -> None:
        """
        Zero out every pixel strictly greater than threshold, applied lazily
        via the transformation pipeline.

        Intended for depth imagery, where zero is the conventional "no
        measurement" sentinel, so out-of-range readings are marked invalid
        rather than passed downstream as real geometry. Positive infinity is
        zeroed too, since it compares greater than any finite threshold. NaN
        is not, because every comparison against NaN is False.

        Args:
            threshold: Values strictly above this are set to zero. Must be
                finite; a non-finite threshold would zero nothing at all.

        Raises:
            ValueError: If threshold is not finite.
        """
        if not np.isfinite(threshold):
            raise ValueError(f"Threshold must be finite, got {threshold}.")

        def _zero_above(image: np.ndarray, threshold=threshold) -> np.ndarray:
            # Copy first: .npy images load as read-only memory-maps, so the
            # masked write below would fail on the original array.
            thresholded: np.ndarray = np.array(image, copy=True)
            thresholded[thresholded > threshold] = 0
            return thresholded

        self.images.transformations.append(_zero_above)

    # =========================================================================
    # ============================ Class Methods ==============================
    # =========================================================================

    @classmethod
    def from_image_files(cls, image_folder_path: Union[Path, str], frame_id: str) -> ImageDataOnDisk:
        """
        Creates a class structure from a folder with .png files, using the file names
        as the timestamps.

        Args:
            image_folder_path (Path | str): Path to the folder with the images.
            frame_id (str): The frame where this image data was collected.
        Returns:
            ImageDataOnDisk: Instance of this class.
        """

        # Get all png files in the designated folder (sorted)
        all_image_files = [str(p) for p in Path(image_folder_path).glob("*.png")]

        # Extract the timestamps and sort them
        timestamps = col_to_dec_arr([s.split('/')[-1][:-4] for s in all_image_files])
        sorted_indices = np.argsort(timestamps)
        timestamps_sorted = timestamps[sorted_indices]

        # Use sorted_indices to sort all_image_files in the same way
        all_image_files_sorted: List[Path] = [Path(all_image_files[i]) for i in sorted_indices]

        # Make sure the mode is what we expect
        with Image.open(str(all_image_files_sorted[0])) as first_image:
            encoding = ImageData.ImageEncoding.from_pillow_str(first_image.mode)
            if encoding != ImageData.ImageEncoding.RGB8 and encoding != ImageData.ImageEncoding.Mono8:
                raise NotImplementedError(f"Unsupported encoding {encoding} for 'from_image_files' method!")
            height = first_image.height
            width = first_image.width
        
        # Return an ImageDataOnDisk class
        return cls(frame_id, timestamps_sorted, height, width, encoding, all_image_files_sorted)
    
    @classmethod
    def from_npy_files(cls, npy_folder_path: Union[Path, str], frame_id: str):
        """
        Creates a class structure from .npy files, where each individual image
        is stored in an .npy file with the timestamp as the name

        Args:
            npy_folder_path (Path | str): Path to the folder with the npy images.
            frame_id (str): The frame where this image data was collected.
        Returns:
            ImageData: Instance of this class.
        """

        # Get all npy files in the designated folder (sorted)
        all_image_files = [str(p) for p in Path(npy_folder_path).glob("*.npy")]

        # Extract the timestamps and sort them
        timestamps = col_to_dec_arr([s.split('/')[-1][:-4] for s in all_image_files])
        sorted_indices = np.argsort(timestamps)
        timestamps_sorted = timestamps[sorted_indices]

        # Use sorted_indices to sort all_image_files in the same way
        all_image_files_sorted: List[Path] = [Path(all_image_files[i]) for i in sorted_indices]

        # Extract width, height, and channels
        first_image = np.load(str(all_image_files_sorted[0]), 'r')
        assert len(first_image.shape) >= 2
        assert len(first_image.shape) < 4
        height = first_image.shape[0]
        width = first_image.shape[1]
        channels = 1
        if len(first_image.shape) > 2: 
            channels = first_image.shape[2]

        # Extract mode and make sure it matches the supported type for this operation
        encoding = ImageData.ImageEncoding.from_dtype_and_channels(first_image.dtype, channels)
        if encoding != ImageData.ImageEncoding._32FC1:
            raise NotImplementedError(f"Only ImageData.ImageEncoding._32FC1 mode implemented for 'from_npy_files', not {encoding}")

        # Return an ImageDataOnDisk class
        return cls(frame_id, timestamps_sorted, height, width, encoding, all_image_files_sorted)

    @classmethod
    def from_ros1_bag(cls, bag_path: Union[Path, str], img_topic: str) -> 'ImageDataOnDisk':
        """
        Creates a class structure from a ROS1 bag file lazily. The bag is
        opened once here to build the index, then closed; a fresh reader is
        opened lazily (and independently per process) the first time image
        bytes are actually accessed, see ``BagLazyImageArray``. Only
        per-message index timestamps are loaded into memory; image bytes are
        read on demand when a specific index is accessed.

        Args:
            bag_path (Path | str): Path to the ``.bag`` file.
            img_topic (str): Topic name of the ``sensor_msgs/msg/Image`` stream.
        Returns:
            ImageDataOnDisk: Instance of this class.
        Raises:
            ValueError: If ``img_topic`` is not present in the bag.
        """
        # Header (seq, stamp.sec, stamp.nanosec) is always a message's first 12 bytes, little-endian.
        return cls._from_bag(bag_path, img_topic, Reader1, get_typestore(Stores.ROS1_NOETIC).deserialize_ros1,
                             struct.Struct('<II'))

    @classmethod
    def from_ros2_bag(cls, bag_path: Union[Path, str], img_topic: str) -> 'ImageDataOnDisk':
        """
        Creates a class structure from a ROS2 bag lazily, in the same way as
        ``from_ros1_bag``: the bag is indexed once here, and image bytes are
        read on demand (with a reader opened independently per process) when
        a specific index is accessed. Messages must be little-endian CDR, which
        is checked with the first message's CDR encapsulation header.

        Args:
            bag_path (Path | str): Path to the ROS2 bag directory.
            img_topic (str): Topic name of the ``sensor_msgs/msg/Image`` or
                ``sensor_msgs/msg/CompressedImage`` stream.
        Returns:
            ImageDataOnDisk: Instance of this class.
        Raises:
            ValueError: If ``img_topic`` is not present in the bag, or the
                messages are not little-endian CDR.
        """
        # A 4-byte CDR encapsulation header precedes stamp.sec (int32) and stamp.nanosec (uint32).
        typestore = Ros2BagWrapper(bag_path, None).get_typestore()
        return cls._from_bag(bag_path, img_topic, Reader2, typestore.deserialize_cdr, struct.Struct('<iI'),
                             require_little_endian_cdr=True)

    @classmethod
    def _from_bag(cls, bag_path: Union[Path, str], img_topic: str, reader_cls: Union[Type[Reader1], Type[Reader2]],
                  deserialize: Callable, header_stamp_struct: struct.Struct,
                  require_little_endian_cdr: bool = False) -> 'ImageDataOnDisk':
        """
        Indexes an image topic in a ROS1 or ROS2 bag and returns an instance
        backed by a ``BagLazyImageArray``. Every message's header stamp is read
        directly from its raw bytes with ``header_stamp_struct`` at offset 4,
        which is checked against the fully deserialized first message.

        Args:
            bag_path (Path | str): Path to the bag.
            img_topic (str): Topic name of the image stream.
            reader_cls (Type[Reader1] | Type[Reader2]): rosbags reader class for the bag format.
            deserialize (Callable): Typestore method that deserializes a raw message for the bag format.
            header_stamp_struct (struct.Struct): Layout of ``(stamp.sec, stamp.nanosec)`` at byte offset 4.
            require_little_endian_cdr (bool): If True, require the first message's CDR encapsulation header to
                declare little-endian byte order (ROS2 bags).
        Returns:
            ImageDataOnDisk: Instance of this class.
        Raises:
            ValueError: If ``img_topic`` is not present in the bag, the
                stamp read with ``header_stamp_struct`` doesn't match the
                deserialized first message's, or ``require_little_endian_cdr``
                is True and the first message isn't little-endian CDR.
        """
        bag_path = Path(bag_path)
        reader = reader_cls(bag_path)
        reader.open()

        try:
            conns = [c for c in reader.connections if c.topic == img_topic]
            if not conns:
                raise ValueError(f"Topic {img_topic!r} not found in bag {bag_path}.")
            conn = conns[0]

            # Single pass: extract metadata from the first message and build a
            # {header_stamp_ns -> recording_time_ns} mapping for all messages.
            frame_id: str = ''
            height: int = 0
            width: int = 0
            encoding: ImageData.ImageEncoding = ImageData.ImageEncoding.RGB8
            pairs: List[tuple] = []  # (header_stamp: Decimal, recording_time_ns: int)

            num_msgs = conn.msgcount
            pbar = tqdm.tqdm(total=num_msgs, desc="Indexing Images...", unit=" msgs")
            for _, rec_ns, rawdata in reader.messages(connections=conns):
                if not pairs:
                    # Byte 1 of the CDR encapsulation header is 0x01 for little-endian, 0x00 for big-endian
                    if require_little_endian_cdr and rawdata[1] != 0x01:
                        raise ValueError(f"Messages in topic {img_topic!r} of bag {bag_path} aren't "
                                         f"little-endian CDR.")
                    msg = deserialize(rawdata, conn.msgtype)
                    frame_id = msg.header.frame_id
                    if conn.msgtype == ImageData._COMPRESSED_MSGTYPE:
                        first_image, encoding = ImageData._decode_compressed_image_msg(msg)
                        height, width = first_image.shape[:2]
                    else:
                        height = msg.height
                        width = msg.width
                        encoding = ImageData.ImageEncoding.from_ros2_str(msg.encoding)
                    sec, nanosec = msg.header.stamp.sec, msg.header.stamp.nanosec
                    if header_stamp_struct.unpack_from(rawdata, 4) != (sec, nanosec):
                        raise ValueError(f"Header stamps in topic {img_topic!r} of bag {bag_path} aren't laid "
                                         f"out as {header_stamp_struct.format!r} at byte offset 4.")
                else:
                    sec, nanosec = header_stamp_struct.unpack_from(rawdata, 4)
                h_stamp = Decimal(sec) + Decimal(nanosec) * Decimal('1e-9')
                pairs.append((h_stamp, rec_ns))
                pbar.update(1)
            pbar.close()
        finally:
            reader.close()

        pairs.sort(key=lambda p: p[0])
        timestamps: List[Decimal] = [p[0] for p in pairs]
        header_to_rec_ns: dict = {int(p[0] * Decimal('1e9')): p[1] for p in pairs}

        instance = cls(frame_id, timestamps, height, width, encoding, [])
        instance.images = BagLazyImageArray(instance, bag_path, conn.id, timestamps, header_to_rec_ns,
                                            conn.msgtype, reader_cls, deserialize)
        return instance

    # =========================================================================
    # ========================= Multi Data Methods ==========================
    # =========================================================================

    def _ensure_matching_image_shape(self, camera_data: CameraData) -> None:
        """
        Raise if ``camera_data``'s ``width``/``height`` don't match this
        ImageDataOnDisk's.

        Args:
            camera_data: The CameraData to check against this ImageDataOnDisk.

        Raises:
            ValueError: If the dimensions don't match.
        """

        if camera_data.width != self.width or camera_data.height != self.height:
            raise ValueError(
                f"camera_data dimensions ({camera_data.width}x{camera_data.height}) do not "
                f"match this ImageDataOnDisk's ({self.width}x{self.height}).")

    def crop_images_to_LiDAR_FOV(self, lidar_v_fov: Tuple[float, float],
                                  camera_data: CameraData) -> None:
        """
        Crop the top and bottom of every image so that the camera's vertical
        FOV matches the given LiDAR vertical FOV.

        The LiDAR vertical FOV is specified in degrees, measured from the
        horizontal plane: positive angles are above horizontal, negative
        angles are below. The crop is applied lazily via the transformation
        pipeline, so no images are read from disk until accessed.

        The crop row boundaries are computed from the camera intrinsic matrix
        ``K`` (specifically ``fy`` and ``cy``). For a pixel row ``v`` in the
        original image, the elevation angle is ``theta = -arctan((v - cy) / fy)``,
        so the row that maps to a given angle is ``v = cy - fy * tan(theta)``.

        No LiDAR-to-camera extrinsic transform is used, so this assumes the
        LiDAR and camera occupy the same position in 3D space (coincident
        centers) with zero relative roll and pitch, i.e. the LiDAR's
        horizontal plane (its 0° elevation reference) coincides with the
        camera's optical plane (the plane spanned by the camera's x-axis and
        forward/z-axis). In practice the two sensors are never truly
        colocated, but this crop is a good approximation as long as the
        physical offset between them is small relative to the distance to
        the scene (e.g. a few cm apart, observing a scene meters away). Any
        real mounting offset in roll, pitch, or position will make the crop
        systematically off, more so at short range. This function also only
        crops rows (vertical FOV); it does not perform any horizontal/azimuth
        cropping.

        Args:
            lidar_v_fov: ``(min_deg, max_deg)`` tuple giving the LiDAR's
                vertical angular range in degrees. Positive is above
                horizontal, negative is below. ``min_deg < max_deg`` is
                required.
            camera_data: A ``CameraData`` instance whose intrinsics are used
                to compute the crop boundaries. Its ``height``, ``K``, and
                ``P`` fields are updated to reflect the new image dimensions.

        Raises:
            ValueError: If ``min_deg >= max_deg``.
            ValueError: If the LiDAR FOV does not intersect the image's
                vertical extent, or if the computed crop has zero height.
        """

        if lidar_v_fov[0] >= lidar_v_fov[1]:
            raise ValueError(
                f"lidar_v_fov min ({lidar_v_fov[0]}) must be less than max ({lidar_v_fov[1]}).")

        self._ensure_matching_image_shape(camera_data)

        fy = float(camera_data.K[1, 1])
        cy = float(camera_data.K[1, 2])

        v_min_rad = np.radians(lidar_v_fov[0])
        v_max_rad = np.radians(lidar_v_fov[1])

        # v_max_deg is the highest elevation → smallest row number (closest to top)
        # v_min_deg is the lowest elevation → largest row number (closest to bottom)
        row_top    = int(np.floor(cy - fy * np.tan(v_max_rad)))
        row_bottom = int(np.ceil( cy - fy * np.tan(v_min_rad)))

        # Clamp to valid pixel range
        row_top    = max(0, row_top)
        row_bottom = min(self.height, row_bottom)

        new_height = row_bottom - row_top
        if new_height <= 0:
            raise ValueError(
                f"LiDAR FOV ({lidar_v_fov[0]}°, {lidar_v_fov[1]}°) does not intersect "
                f"the image's vertical extent (height={self.height}, cy={cy}, fy={fy}).")

        # Register the crop as a lazy transformation
        def _crop(image: np.ndarray) -> np.ndarray:
            return image[row_top:row_bottom, :]

        self.images.transformations.append(_crop)
        self.height = new_height

        # Update camera intrinsics to match the cropped image
        new_cy = cy - row_top
        camera_data.height = new_height
        camera_data.K[1, 2] = new_cy
        camera_data.P[1, 2] = new_cy

    @staticmethod
    def _build_undistort_map(K: np.ndarray, D: np.ndarray, R: np.ndarray, new_K: np.ndarray,
                              size_cv2: Tuple, distortion_model: CameraData.DistortionModel
                              ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build ``cv2.remap`` maps that undistort (and, via ``R``, rectify)
        imagery for a single camera.

        Args:
            K: The camera's 3x3 intrinsic matrix.
            D: The camera's distortion coefficients.
            R: The 3x3 rectification rotation to apply (identity for mono).
            new_K: The target 3x3 camera matrix for the undistorted imagery.
            size_cv2: ``(width, height)`` of the imagery.
            distortion_model: The distortion model of the camera.

        Returns:
            Tuple of ``(map1, map2)`` as returned by
            ``cv2.initUndistortRectifyMap``/``cv2.fisheye.initUndistortRectifyMap``.

        Raises:
            NotImplementedError: If ``distortion_model`` is not supported.
        """

        if distortion_model == CameraData.DistortionModel.RADIAL_TANGENTIAL:
            return cv2.initUndistortRectifyMap(K, D, R, new_K, size_cv2, cv2.CV_32FC1)
        elif distortion_model == CameraData.DistortionModel.EQUIDISTANT:
            return cv2.fisheye.initUndistortRectifyMap(K, D.reshape(4, 1), R, new_K, size_cv2, cv2.CV_32FC1)
        else:
            raise NotImplementedError(
                f"Undistortion does not support distortion model {distortion_model}.")

    def undistort_imagery_mono(self, camera_data: CameraData) -> None:
        """
        Undistort every image using ``camera_data``'s already-computed target
        camera matrix (``P``'s intrinsic part), e.g. as produced by
        ``CameraData.from_user_mono``/``CameraData.from_kalibr_mono``.
        Afterwards, ``camera_data``'s ``K`` is updated to match and ``D`` is
        zeroed.

        The undistortion is applied lazily via the transformation pipeline,
        so no images are read from disk until accessed. Image dimensions are
        unchanged; only pixel content is remapped.

        Args:
            camera_data: The CameraData providing the distortion model,
                coefficients, and target ``P``. Its ``width``/``height`` must
                match this ImageDataOnDisk's. Its ``K`` and ``D`` are updated
                to describe the undistorted imagery.

        Raises:
            ValueError: If ``camera_data``'s dimensions don't match this
                ImageDataOnDisk's.
            NotImplementedError: If ``camera_data.distortion_model`` is not
                supported.
        """

        self._ensure_matching_image_shape(camera_data)
        size_cv2: Tuple = (self.width, self.height)
        new_K = camera_data.P[:3, :3].copy()

        map1, map2 = self._build_undistort_map(
            camera_data.K, camera_data.D, camera_data.R, new_K, size_cv2, camera_data.distortion_model)

        def _undistort(image: np.ndarray) -> np.ndarray:
            return cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR)

        self.images.transformations.append(_undistort)

        camera_data.K = new_K
        camera_data.D = np.zeros_like(camera_data.D)

    @staticmethod
    def undistort_imagery_stereo(image_data_left: ImageDataOnDisk, image_data_right: ImageDataOnDisk,
                                 camera_data_left: CameraData, camera_data_right: CameraData) -> None:
        """
        Undistort and rectify a stereo image pair using ``camera_data_left``'s
        and ``camera_data_right``'s already-computed rectification (``R``) and
        rectified projection matrix (``P``), e.g. as produced by
        ``CameraData.from_kalibr_stereo``. Afterwards, each camera's ``K`` is
        updated to the rectified projection's intrinsics, ``D`` is zeroed,
        and ``R`` is reset to identity, since each image is now already
        sitting in its own rectified frame and no further rotation is needed
        to interpret it. ``P`` is left unchanged, since it still correctly
        describes the projection (including, for the right camera, the
        stereo baseline) of the now-rectified image.

        The undistortion/rectification is applied lazily via each
        ImageDataOnDisk's transformation pipeline, so no images are read from
        disk until accessed. Image dimensions are unchanged; only pixel
        content is remapped.

        Assumes ``image_data_left`` and ``image_data_right`` are already
        matched entry-for-entry (same length, each index corresponding to
        the same capture instant). Call ``ImageDataOnDisk.crop_to_matched``
        on the pair beforehand if their timestamps aren't already aligned.

        Args:
            image_data_left: The left camera's imagery.
            image_data_right: The right camera's imagery.
            camera_data_left: The left camera's calibration, including its
                rectification ``R`` and rectified ``P``. Its ``width``/
                ``height`` must match ``image_data_left``'s. Its ``K``, ``D``,
                and ``R`` are updated to describe the undistorted imagery.
            camera_data_right: The right camera's calibration, matching
                ``image_data_right``, updated the same way as
                ``camera_data_left``.

        Raises:
            ValueError: If either CameraData's dimensions don't match its
                corresponding ImageDataOnDisk's, if
                ``camera_data_left.timeshift_cam_imu`` doesn't match
                ``camera_data_right.timeshift_cam_imu``, or if
                ``image_data_left`` and ``image_data_right`` don't have the
                same number of entries.
            NotImplementedError: If either camera's ``distortion_model`` is
                not supported.
        """

        if camera_data_left.timeshift_cam_imu != camera_data_right.timeshift_cam_imu:
            raise ValueError(
                "camera_data_left.timeshift_cam_imu "
                f"({camera_data_left.timeshift_cam_imu}) does not match "
                f"camera_data_right.timeshift_cam_imu ({camera_data_right.timeshift_cam_imu}). "
                "Call CameraData.align_ImageData_and_CameraData_to_imu_ts() on both cameras first.")

        if image_data_left.len() != image_data_right.len():
            raise ValueError(
                f"image_data_left has {image_data_left.len()} entries but "
                f"image_data_right has {image_data_right.len()}. "
                "Call ImageDataOnDisk.crop_to_matched() on the pair first.")

        for image_data, camera_data in ((image_data_left, camera_data_left),
                                        (image_data_right, camera_data_right)):
            image_data._ensure_matching_image_shape(camera_data)
            size_cv2: Tuple = (image_data.width, image_data.height)
            new_K = camera_data.P[:3, :3].copy()

            map1, map2 = ImageDataOnDisk._build_undistort_map(
                camera_data.K, camera_data.D, camera_data.R, new_K, size_cv2, camera_data.distortion_model)

            def _undistort(image: np.ndarray, map1=map1, map2=map2) -> np.ndarray:
                return cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR)

            image_data.images.transformations.append(_undistort)

            camera_data.K = new_K
            camera_data.R = np.eye(3, dtype=np.float64)
            camera_data.D = np.zeros_like(camera_data.D)

    @staticmethod
    def crop_to_matched(data1: ImageDataOnDisk, data2: ImageDataOnDisk, tolerance: Decimal) -> None:
        """
        Crop two ImageDataOnDisk objects in place so only mutually-matched
        entries remain, keeping ``.images`` in sync with ``.timestamps`` for
        both objects.

        Args:
            data1: The first ImageDataOnDisk object, cropped in place.
            data2: The second ImageDataOnDisk object, cropped in place.
            tolerance: Maximum allowed absolute time difference between
                matched timestamps.
        """

        mask1, mask2 = SequentialData.crop_to_matched(data1, data2, tolerance)
        data1.images = data1.images[mask1]
        data2.images = data2.images[mask2]