from contextlib import redirect_stdout
from decimal import Decimal
import io
import multiprocessing
from multiprocessing.shared_memory import SharedMemory
import numpy as np
import os
import queue
from rich.console import Console
from rich.table import Table
from robotdataprocess.data_types.Data import ROSMsgLibType
from robotdataprocess.data_types.SequentialData.SequentialData import SequentialData
import robotdataprocess.ros.RosPublisher as RosPublisher
from robotdataprocess.ros.RosPublisher import _SingleDataPublisher
from robotdataprocess.utils.ModuleImporter import ModuleImporter
import signal
import sys
import threading
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple
import unittest
from unittest.mock import MagicMock, patch

TOPIC = '/cam/img'
TIMER_TS = [10.0, 10.5, 11.0, 12.75, 13.0, 13.25, 14.0, 15.5, 16.0, 17.0]


class _FakeClock:
    """Deterministic stand-in for the ``time`` module referenced inside RosPublisher."""

    def __init__(self, now: float):
        self.now: float = now
        self.monotonic_values: List[float] = []
        self.sleeps: List[float] = []
        self.on_sleep: Optional[Callable[[float], None]] = None

    def monotonic(self) -> float:
        """Returns the next scripted value if any, otherwise the fixed ``now``."""
        if len(self.monotonic_values) > 0:
            self.now = self.monotonic_values.pop(0)
        return self.now

    def sleep(self, secs: float) -> None:
        """Records the sleep duration and runs the optional hook instead of sleeping."""
        self.sleeps.append(secs)
        if self.on_sleep is not None:
            self.on_sleep(secs)


class _FakeValue:
    """Stand-in for a Manager ``Value`` proxy."""

    def __init__(self, value: int):
        self.value: int = value


class _FakeManager:
    """In-process stand-in for ``multiprocessing.Manager`` (no server process)."""

    def __init__(self):
        self.shutdown_calls: int = 0
        self.dicts: List[dict] = []

    def Value(self, typecode: str, value: int) -> _FakeValue:
        """Returns a plain value holder."""
        return _FakeValue(value)

    def dict(self) -> dict:
        """Returns (and remembers) a plain dict."""
        new_dict: dict = {}
        self.dicts.append(new_dict)
        return new_dict

    def list(self) -> list:
        """Returns a plain list."""
        return []

    def shutdown(self) -> None:
        """Counts shutdown calls."""
        self.shutdown_calls += 1


class _FakeProcess:
    """Records a ``Process`` target/args without forking."""

    def __init__(self, target: Callable, args: tuple):
        self.target: Callable = target
        self.args: tuple = args
        self.started: bool = False
        self.join_calls: int = 0
        self.alive: bool = False
        self.on_start: Optional[Callable[['_FakeProcess'], None]] = None
        self.on_join: Optional[Callable[['_FakeProcess'], None]] = None

    def start(self) -> None:
        """Marks the process as started and runs the optional hook."""
        self.started = True
        if self.on_start is not None:
            self.on_start(self)

    def join(self, timeout: Optional[float] = None) -> None:
        """Counts joins, runs the optional hook, then marks the process dead."""
        self.join_calls += 1
        if self.on_join is not None:
            self.on_join(self)
        self.alive = False

    def is_alive(self) -> bool:
        """Returns the scripted liveness."""
        return self.alive


class _FakeData:
    """Minimal duck-typed SequentialData recording every ROS call made on it."""

    def __init__(self, timestamps: List[float], payloads: Optional[Dict[int, Any]] = None):
        self.timestamps: np.ndarray = np.array([Decimal(str(t)) for t in timestamps], dtype=object)
        self.payloads: Dict[int, Any] = payloads if payloads is not None else {}
        self.type_calls: List[tuple] = []
        self.msg_calls: List[tuple] = []
        self.raise_on_msg: Optional[BaseException] = None

    def len(self) -> int:
        """Number of entries."""
        return len(self.timestamps)

    def get_ros_msg_type(self, libtype: ROSMsgLibType, *type_arg: str) -> str:
        """Records the call and returns a sentinel type."""
        self.type_calls.append((libtype,) + type_arg)
        return 'FakeType'

    def get_ros_msg(self, libtype: ROSMsgLibType, idx: int, *type_arg: str) -> SimpleNamespace:
        """Records the call and returns a message carrying ``idx`` (and ``data`` if a payload exists)."""
        self.msg_calls.append((libtype, idx) + type_arg)
        if self.raise_on_msg is not None:
            raise self.raise_on_msg
        if idx in self.payloads:
            return SimpleNamespace(idx=idx, data=self.payloads[idx])
        return SimpleNamespace(idx=idx)


class _FakeLive:
    """Records the tables and console prints of a ``rich.live.Live`` context."""

    def __init__(self, renderable: Table, refresh_per_second: int, screen: bool):
        self.tables: List[Table] = [renderable]
        self.refresh_per_second: int = refresh_per_second
        self.screen: bool = screen
        self.console: MagicMock = MagicMock()

    def __enter__(self) -> '_FakeLive':
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def update(self, table: Table) -> None:
        """Records a refreshed table."""
        self.tables.append(table)


class _RosPublisherLockBase(unittest.TestCase):
    """Shared fakes: clock, Manager, Process, Queue, optional rospy module, ROS2 node."""

    def setUp(self):
        self.clock: _FakeClock = _FakeClock(100.0)
        self.manager: _FakeManager = _FakeManager()
        self.procs: List[_FakeProcess] = []
        self.on_spawn: Optional[Callable[[_FakeProcess], None]] = None
        self.queue_sizes: List[int] = []
        self.node: MagicMock = MagicMock()
        self.stop_event: threading.Event = threading.Event()
        test_case = self

        # A real class (typeguard checks ``Union[Process, None]`` annotations against it)
        class _RegisteredFakeProcess(_FakeProcess):
            def __init__(self, target: Callable, args: tuple):
                super().__init__(target, args)
                test_case._register(self)

        patchers = [patch.object(RosPublisher, 'time', self.clock),
                    patch.object(RosPublisher, 'Process', _RegisteredFakeProcess),
                    patch.object(RosPublisher, 'Manager', return_value=self.manager),
                    patch.object(RosPublisher.multiprocessing, 'Queue', side_effect=self._make_queue)]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

        # Restore SIGALRM state touched by the shared-memory code path
        self.addCleanup(signal.signal, signal.SIGALRM, signal.getsignal(signal.SIGALRM))
        self.addCleanup(signal.setitimer, signal.ITIMER_REAL, 0.0)

    def _register(self, proc: _FakeProcess) -> None:
        """Remembers a newly created fake process and lets the test customise it."""
        self.procs.append(proc)
        if self.on_spawn is not None:
            self.on_spawn(proc)

    def _make_queue(self, maxsize: int) -> queue.Queue:
        """Replaces ``multiprocessing.Queue`` with a thread queue of the same size."""
        self.queue_sizes.append(maxsize)
        return queue.Queue(maxsize=maxsize)

    def _install_fake_rospy(self) -> ModuleType:
        """Injects a fake ``rospy`` module (ROS1 is not installed in this container)."""
        rospy = ModuleType('rospy')
        rospy.init_node = MagicMock()
        rospy.Publisher = MagicMock()
        rospy.is_shutdown = MagicMock(return_value=False)
        rospy.sleep = MagicMock()
        rospy.Timer = MagicMock()
        rospy.Duration = MagicMock(side_effect=lambda secs: ('Duration', secs))
        rospy.loginfo = MagicMock()
        rospy.signal_shutdown = MagicMock()
        rospy.Time = MagicMock(side_effect=lambda secs, nsecs: ('Time', secs, nsecs))
        patchers = [patch.dict(sys.modules, {'rospy': rospy}),
                    patch.dict(ModuleImporter._module_cache, {'rospy': rospy})]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        return rospy

    def _make_pub(self, data: _FakeData, libtype: ROSMsgLibType = ROSMsgLibType.RCLPY,
                  type_name: Optional[str] = None, hertz: float = 10.0, wait_for_sub: bool = False,
                  num_workers: int = 1, verbose: bool = False, stats_dict: Optional[dict] = None,
                  latched: bool = False,
                  publish_mode: _SingleDataPublisher.PublishMode = _SingleDataPublisher.PublishMode.PUB_LAST
                  ) -> _SingleDataPublisher:
        """Builds a publisher through the real ``__init__`` with all process machinery faked."""
        node = self.node if libtype == ROSMsgLibType.RCLPY else None
        return _SingleDataPublisher(libtype, node, data, TOPIC, type_name, hertz, self.stop_event, wait_for_sub,
                                    num_workers, verbose, stats_dict, latched, publish_mode)

    def _ros2_logs(self) -> List[str]:
        """All messages sent to the fake ROS2 node logger, in order."""
        logs: List[str] = []
        for call in self.node.get_logger.return_value.info.call_args_list:
            logs.append(call[0][0])
        return logs

    @staticmethod
    def _fill_queue(pub: _SingleDataPublisher, data: _FakeData, indices: List[int],
                    ts_override: Optional[Dict[int, float]] = None) -> None:
        """Puts pre-built (idx, ts, msg, None) payloads on the worker queue."""
        for idx in indices:
            ts = float(data.timestamps[idx])
            if ts_override is not None and idx in ts_override:
                ts = ts_override[idx]
            pub.worker_queue.put((idx, ts, SimpleNamespace(idx=idx), None))

    @staticmethod
    def _published_indices(pub: _SingleDataPublisher) -> List[int]:
        """Indices of the messages handed to ``publisher.publish``, in order."""
        indices: List[int] = []
        for call in pub.publisher.publish.call_args_list:
            indices.append(call[0][0].idx)
        return indices

    @staticmethod
    def _make_shm(content: bytes) -> str:
        """Creates a shared-memory block holding ``content`` and returns its name."""
        shm = SharedMemory(create=True, size=len(content))
        shm.buf[:len(content)] = content
        name = shm.name
        shm.close()
        return name

    @staticmethod
    def _shm_exists(name: str) -> bool:
        """True if the named shared-memory block still exists (cleans up nothing)."""
        try:
            shm = SharedMemory(name=name)
        except FileNotFoundError:
            return False
        shm.close()
        return True


class TestResourceTrackerLock(unittest.TestCase):
    """Locks the resource-tracker neutralisation done at import time."""

    def test_neutralize_resource_tracker(self):
        """All tracker hooks become no-ops returning None."""
        RosPublisher.neutralize_resource_tracker()
        tracker = multiprocessing.shared_memory.resource_tracker
        self.assertEqual(type(tracker).__name__, 'DummyTracker')
        self.assertIsNone(tracker.register('/x', 'shared_memory'))
        self.assertIsNone(tracker.unregister('/x', 'shared_memory'))
        self.assertIsNone(tracker.ensure_running())
        self.assertIsNone(RosPublisher.resource_tracker.register('/x', 'shared_memory'))
        self.assertIsNone(RosPublisher.resource_tracker.unregister('/x', 'shared_memory'))

    def test_module_constants(self):
        """Module constants used for queue sizes, restart jumps and the clock topic."""
        self.assertEqual(RosPublisher.ROS_PUB_QUEUE_SIZE, 10)
        self.assertEqual(RosPublisher.MSG_QUEUE_MAX_SIZE, 20)
        self.assertEqual(RosPublisher.RESTART_JUMP_MSGS, 5)
        self.assertEqual(RosPublisher.CLOCK_TOPIC, '/clock')
        self.assertEqual(RosPublisher.CLOCK_HZ, 100.0)
        self.assertEqual(_SingleDataPublisher.PublishMode.PUB_LAST.value, 0)
        self.assertEqual(_SingleDataPublisher.PublishMode.PUB_ALL.value, 1)


class TestSingleDataPublisherInitLock(_RosPublisherLockBase):
    """Locks ``_SingleDataPublisher.__init__`` and ``log_msg_to_ros``."""

    def test_init_rclpy_state_workers_and_publisher(self):
        """ROS2 init: attributes, 3 workers without shared memory, publisher/timer creation, init log."""
        data = _FakeData([5.25, 6.0, 7.5])
        pub = self._make_pub(data, hertz=10.0, num_workers=3)

        # Plain attributes and timing
        self.assertEqual(pub.timer_freq, 20.0)
        self.assertEqual(pub.first_ts, 5.25)
        self.assertEqual(pub.start_time, 101.0)
        self.assertEqual(pub.prev_time, 101.0)
        self.assertEqual(pub.prev_console_update_time, 101.0)
        self.assertEqual(pub.index.value, 0)
        self.assertEqual(pub.skipped_msgs, 0)
        self.assertFalse(pub._is_finished)
        self.assertFalse(pub.restart_when_behind)
        self.assertIsNone(pub.next_msg)
        self.assertIsNone(pub._last_pub)
        self.assertEqual(pub.local_buf, {})
        self.assertEqual(pub._behind_secs_sum, 0.0)
        self.assertEqual(pub._behind_secs_count, 0)
        self.assertEqual(self.queue_sizes, [20])

        # Worker processes: one per worker id, RCLPY never uses shared memory
        self.assertEqual(len(self.procs), 3)
        for worker_id in range(3):
            proc = self.procs[worker_id]
            self.assertEqual(proc.target, pub._message_worker)
            self.assertEqual(proc.args, (worker_id, pub.stop_event_workers, None, False))
            self.assertTrue(proc.started)
        self.assertEqual(pub.workers, self.procs)

        # Type lookup, publisher, timer and init log
        self.assertEqual(data.type_calls, [(ROSMsgLibType.RCLPY,)])
        self.node.create_publisher.assert_called_once_with('FakeType', TOPIC, 10)
        self.assertEqual(pub.publisher, self.node.create_publisher.return_value)
        self.node.create_timer.assert_called_once_with(0.05, pub._timer_callback)
        self.assertEqual(pub.timer, self.node.create_timer.return_value)
        self.assertEqual(self._ros2_logs(), ['robotdataprocess_publisher__cam_img intialized!'])

    @unittest.skipIf(os.getenv("SKIP_ROS2_TESTS") == "True", "ROS2 not installed")
    def test_init_rclpy_latched_qos_and_explicit_type(self):
        """Latched ROS2 publisher uses a TRANSIENT_LOCAL/RELIABLE QoS of depth 10; type is forwarded."""
        qos_module = ModuleImporter.get_module('rclpy.qos')
        data = _FakeData([1.0])
        self._make_pub(data, type_name='Path', latched=True)
        self.assertEqual(data.type_calls, [(ROSMsgLibType.RCLPY, 'Path')])
        args = self.node.create_publisher.call_args[0]
        self.assertEqual(args[0:2], ('FakeType', TOPIC))
        qos = args[2]
        self.assertIsInstance(qos, qos_module.QoSProfile)
        self.assertEqual(qos.depth, 10)
        self.assertEqual(qos.durability, qos_module.QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.assertEqual(qos.reliability, qos_module.QoSReliabilityPolicy.RELIABLE)

    def test_init_rclpy_wait_for_sub_spins_and_resets_timing(self):
        """ROS2 wait_for_sub spins until a subscriber appears, then restarts the 1 s ramp-up."""
        fake_rclpy = SimpleNamespace(spin_once=MagicMock())
        patcher = patch.dict(ModuleImporter._module_cache, {'rclpy': fake_rclpy})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.node.create_publisher.return_value.get_subscription_count.side_effect = [0, 0, 1]
        self.clock.monotonic_values = [100.0, 250.5]
        pub = self._make_pub(_FakeData([1.0, 2.0]), hertz=4.0, wait_for_sub=True)
        self.assertEqual(fake_rclpy.spin_once.call_count, 2)
        for call in fake_rclpy.spin_once.call_args_list:
            self.assertEqual(call[0], (self.node,))
            self.assertEqual(call[1], {'timeout_sec': 0.125})
        self.assertEqual(pub.start_time, 251.5)
        self.assertEqual(pub.prev_time, 251.5)
        self.assertEqual(pub.prev_console_update_time, 251.5)

    def test_init_rclpy_wait_for_sub_stops_on_stop_event(self):
        """A stream nobody subscribes to (a replay's camera_info) stops waiting once the run is told to stop."""
        fake_rclpy = SimpleNamespace(spin_once=MagicMock(side_effect=lambda *a, **k: (
            self.stop_event.set() if fake_rclpy.spin_once.call_count == 2 else None)))
        patcher = patch.dict(ModuleImporter._module_cache, {'rclpy': fake_rclpy})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.node.create_publisher.return_value.get_subscription_count.return_value = 0
        self._make_pub(_FakeData([1.0]), wait_for_sub=True)
        self.assertEqual(fake_rclpy.spin_once.call_count, 2)

    def test_init_rospy_publisher_timer_and_shared_memory_workers(self):
        """ROS1 init: node name, latched Publisher kwargs, Timer period, workers use shared memory."""
        rospy = self._install_fake_rospy()
        stats = {TOPIC: {'log_queue': []}}
        pub = self._make_pub(_FakeData([1.0, 2.0]), libtype=ROSMsgLibType.ROSPY, num_workers=2,
                             stats_dict=stats, latched=True)
        rospy.init_node.assert_called_once_with('robotdataprocess_publisher__cam_img', anonymous=True)
        rospy.Publisher.assert_called_once_with(TOPIC, 'FakeType', queue_size=10, latch=True)
        self.assertEqual(pub.publisher, rospy.Publisher.return_value)
        rospy.Duration.assert_called_once_with(0.05)
        rospy.Timer.assert_called_once_with(('Duration', 0.05), pub._timer_callback)
        for worker_id in range(2):
            self.assertEqual(self.procs[worker_id].args, (worker_id, pub.stop_event_workers, stats, True))
        rospy.loginfo.assert_called_once_with('robotdataprocess_publisher__cam_img intialized!')
        self.assertEqual(stats[TOPIC]['log_queue'], ['robotdataprocess_publisher__cam_img intialized!'])

    def test_init_rospy_wait_for_sub_until_connection(self):
        """ROS1 wait_for_sub sleeps 1/timer_freq until a connection appears."""
        rospy = self._install_fake_rospy()
        rospy.Publisher.return_value.get_num_connections.side_effect = [0, 0, 0, 2]
        self.clock.monotonic_values = [100.0, 300.0]
        pub = self._make_pub(_FakeData([1.0]), libtype=ROSMsgLibType.ROSPY, hertz=8.0, wait_for_sub=True)
        self.assertEqual(rospy.sleep.call_args_list, [unittest.mock.call(1.0 / 16.0)] * 3)
        self.assertEqual(pub.start_time, 301.0)

    def test_init_rospy_wait_for_sub_stops_on_stop_event(self):
        """ROS1 wait_for_sub also stops waiting once the run is told to stop."""
        rospy = self._install_fake_rospy()
        rospy.Publisher.return_value.get_num_connections.return_value = 0
        rospy.is_shutdown.return_value = False
        rospy.sleep.side_effect = lambda *a: self.stop_event.set()
        self._make_pub(_FakeData([1.0]), libtype=ROSMsgLibType.ROSPY, wait_for_sub=True)
        self.assertEqual(rospy.sleep.call_count, 1)

    def test_init_rospy_wait_for_sub_stops_on_shutdown(self):
        """ROS1 wait_for_sub also stops waiting once rospy is shut down."""
        rospy = self._install_fake_rospy()
        rospy.Publisher.return_value.get_num_connections.return_value = 0
        rospy.is_shutdown.side_effect = [False, True]
        self._make_pub(_FakeData([1.0]), libtype=ROSMsgLibType.ROSPY, wait_for_sub=True)
        self.assertEqual(rospy.sleep.call_count, 1)

    def test_init_other_libtype(self):
        """A non-ROS libtype has no shared-memory decision (workers crash) and creates no publisher."""
        # NOTE: locks current behaviour; suspected bug: use_shared_mem unbound for non-ROS libtypes
        with self.assertRaises(UnboundLocalError):
            self._make_pub(_FakeData([1.0]), libtype=ROSMsgLibType.ROSBAGS, num_workers=1)
        pub = self._make_pub(_FakeData([1.0]), libtype=ROSMsgLibType.ROSBAGS, num_workers=0)
        self.assertFalse(hasattr(pub, 'publisher'))
        self.assertFalse(hasattr(pub, 'timer'))

        # wait_for_sub has nothing to wait on, but still restarts the ramp-up
        self.clock.monotonic_values = [10.0, 40.0]
        pub = self._make_pub(_FakeData([1.0]), libtype=ROSMsgLibType.ROSBAGS, num_workers=0, wait_for_sub=True)
        self.assertEqual(pub.start_time, 41.0)

    def test_log_msg_to_ros_stats_dict_gating(self):
        """Console queue is appended only for a truthy stats_dict argument, but into self.stats_dict."""
        own_stats = {TOPIC: {'log_queue': []}}
        pub = self._make_pub(_FakeData([1.0]), stats_dict=own_stats)
        own_stats[TOPIC]['log_queue'].clear()
        pub.log_msg_to_ros('a', None)
        pub.log_msg_to_ros('b', {})
        self.assertEqual(own_stats[TOPIC]['log_queue'], [])

        # NOTE: locks current behaviour; suspected bug: gate uses the argument, write uses self.stats_dict
        pub.log_msg_to_ros('c', {'other': 1})
        self.assertEqual(own_stats[TOPIC]['log_queue'], ['c'])
        self.assertEqual(self._ros2_logs()[-3:], ['a', 'b', 'c'])


class TestSingleDataPublisherWorkerLock(_RosPublisherLockBase):
    """Locks ``_SingleDataPublisher._message_worker``."""

    def _drain(self, pub: _SingleDataPublisher) -> List[tuple]:
        """Removes and returns every payload currently on the worker queue."""
        items: List[tuple] = []
        while not pub.worker_queue.empty():
            items.append(pub.worker_queue.get_nowait())
        return items

    def test_worker_round_robin_and_type_forwarding(self):
        """Worker 1 of 3 over 7 items builds indices 1 and 4 with the given msg type."""
        data = _FakeData([1.0, 1.5, 2.25, 3.0, 3.5, 4.0, 5.0])
        pub = self._make_pub(data, type_name='Path', num_workers=3)
        pub._message_worker(1, threading.Event(), None, False)
        self.assertEqual(data.msg_calls, [(ROSMsgLibType.RCLPY, 1, 'Path'), (ROSMsgLibType.RCLPY, 4, 'Path')])
        items = self._drain(pub)
        self.assertEqual([(i[0], i[1], i[2].idx, i[3]) for i in items], [(1, 1.5, 1, None), (4, 3.5, 4, None)])
        self.assertEqual(self._ros2_logs()[-1], 'Worker process /cam/img_1 shutting down...')

    def test_worker_skips_already_published_and_stops_on_event(self):
        """Indices below the publisher index are skipped; a set stop event ends the loop."""
        data = _FakeData([1.0, 1.5, 2.25, 3.0, 3.5, 4.0, 5.0])
        pub = self._make_pub(data, num_workers=3)
        pub.index.value = 4
        pub._message_worker(0, threading.Event(), None, False)
        self.assertEqual(data.msg_calls, [(ROSMsgLibType.RCLPY, 6)])
        self.assertEqual([i[0] for i in self._drain(pub)], [6])

        stopped = threading.Event()
        stopped.set()
        data.msg_calls.clear()
        pub._message_worker(1, stopped, None, False)
        self.assertEqual(data.msg_calls, [])
        self.assertTrue(pub.worker_queue.empty())

    def test_worker_shared_memory_bytes_and_list_payloads(self):
        """Non-empty data moves to shared memory (msg data stripped); empty/no data stays in-band."""
        data = _FakeData([1.0, 2.0, 3.0, 4.0],
                         payloads={0: b'\x01\x02\x03', 1: [7, 8, 9, 250], 2: b''})
        pub = self._make_pub(data)
        pub._message_worker(0, threading.Event(), None, True)
        items = self._drain(pub)
        self.assertEqual([i[0] for i in items], [0, 1, 2, 3])
        self.assertEqual([i[1] for i in items], [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(items[0][2].data, b'')
        self.assertEqual(items[1][2].data, [])
        self.assertEqual(items[2][2].data, b'')
        self.assertFalse(hasattr(items[3][2], 'data'))
        self.assertIsNone(items[2][3])
        self.assertIsNone(items[3][3])
        expected = {0: b'\x01\x02\x03', 1: bytes([7, 8, 9, 250])}
        for idx in [0, 1]:
            shm = SharedMemory(name=items[idx][3])
            self.assertEqual(bytes(shm.buf[:len(expected[idx])]), expected[idx])
            shm.close()
            shm.unlink()

    def test_worker_shared_memory_round_trip_through_pop(self):
        """A shared-memory payload is restored by _pop_msg_with_index and the block is unlinked."""
        data = _FakeData([1.0, 2.0], payloads={0: b'abc', 1: b'\x00\xff'})
        pub = self._make_pub(data)
        pub._message_worker(0, threading.Event(), None, True)
        first = pub._pop_msg_with_index(0)
        shm_name_1 = pub.local_buf[1][2]
        second = pub._pop_msg_with_index(1)
        self.assertEqual((first[0], first[1], first[2].data), (0, 1.0, b'abc'))
        self.assertEqual((second[0], second[1], second[2].data), (1, 2.0, b'\x00\xff'))
        self.assertFalse(self._shm_exists(shm_name_1))

    def test_worker_shared_memory_timeout_falls_back_in_band(self):
        """A SharedMemory stall (SIGALRM handler) logs and disables shared memory for later messages."""
        data = _FakeData([1.0, 2.0], payloads={0: b'\x05\x06', 1: b'\x07'})
        pub = self._make_pub(data)
        shm_calls: List[dict] = []

        def stalled_shm(**kwargs: Any) -> None:
            shm_calls.append(kwargs)
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.getsignal(signal.SIGALRM)(signal.SIGALRM, None)

        with patch.object(RosPublisher, 'SharedMemory', side_effect=stalled_shm):
            pub._message_worker(0, threading.Event(), None, True)
        self.assertEqual(shm_calls, [{'create': True, 'size': 2}])
        items = self._drain(pub)
        self.assertEqual([(i[0], i[2].data, i[3]) for i in items], [(0, b'\x05\x06', None), (1, b'\x07', None)])
        self.assertTrue(self._ros2_logs()[-2].startswith('Calls to SharedMemory freezing!'))

    def test_worker_queue_full_retries_then_drops_stale_shared_memory(self):
        """A full queue makes the worker sleep; once the index passes it, its shm block is unlinked."""
        data = _FakeData([1.0, 2.0], payloads={0: b'\x09\x08'})
        pub = self._make_pub(data, hertz=1000.0)
        pub.worker_queue = queue.Queue(maxsize=1)
        pub.worker_queue.put('blocker')
        created: List[str] = []
        real_shm = RosPublisher.SharedMemory

        def recording_shm(**kwargs: Any) -> SharedMemory:
            shm = real_shm(**kwargs)
            if kwargs.get('create'):
                created.append(shm.name)
            return shm

        def advance_index(secs: float) -> None:
            pub.index.value = 5

        self.clock.on_sleep = advance_index
        with patch.object(RosPublisher, 'SharedMemory', side_effect=recording_shm):
            pub._message_worker(0, threading.Event(), None, True)
        self.assertEqual(self.clock.sleeps, [1.0 / 2000.0])
        self.assertEqual(len(created), 1)
        self.assertFalse(self._shm_exists(created[0]))
        self.assertEqual(pub.worker_queue.get_nowait(), 'blocker')
        self.assertEqual(data.msg_calls, [(ROSMsgLibType.RCLPY, 0)])

    def test_worker_queue_full_in_band_payload_dropped(self):
        """An in-band payload stuck behind a full queue is dropped once the index passes it."""
        data = _FakeData([1.0, 2.0, 3.0], payloads={0: b'\x01'})
        pub = self._make_pub(data, hertz=1000.0)
        pub.worker_queue = queue.Queue(maxsize=1)
        pub.worker_queue.put('blocker')
        removed: List[Any] = []

        def publisher_catches_up(secs: float) -> None:
            removed.append(pub.worker_queue.get_nowait())
            pub.index.value = 2

        self.clock.on_sleep = publisher_catches_up
        pub._message_worker(0, threading.Event(), None, False)
        self.assertEqual(self.clock.sleeps, [1.0 / 2000.0])
        self.assertEqual(removed, ['blocker'])
        self.assertEqual(data.msg_calls, [(ROSMsgLibType.RCLPY, 0), (ROSMsgLibType.RCLPY, 2)])
        self.assertEqual(pub.worker_queue.get_nowait()[0], 2)
        self.assertTrue(pub.worker_queue.empty())

    def test_worker_stop_event_while_waiting_unlinks_shared_memory(self):
        """A stop event seen while the payload is pending also unlinks its shm block."""
        data = _FakeData([1.0], payloads={0: b'\x01'})
        pub = self._make_pub(data)
        stop = threading.Event()
        real_shm = RosPublisher.SharedMemory
        created: List[str] = []

        def set_stop_after_create(**kwargs: Any) -> SharedMemory:
            shm = real_shm(**kwargs)
            if kwargs.get('create'):
                created.append(shm.name)
                stop.set()
            return shm

        with patch.object(RosPublisher, 'SharedMemory', side_effect=set_stop_after_create):
            pub._message_worker(0, stop, None, True)
        self.assertTrue(pub.worker_queue.empty())
        self.assertFalse(self._shm_exists(created[0]))

    def test_worker_rospy_node_and_broken_pipe(self):
        """ROS1 workers init their own node; a BrokenPipeError is swallowed and shutdown is logged."""
        rospy = self._install_fake_rospy()
        data = _FakeData([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        pub = self._make_pub(data, libtype=ROSMsgLibType.ROSPY, num_workers=3)
        rospy.loginfo.reset_mock()
        data.raise_on_msg = BrokenPipeError()
        pub._message_worker(2, threading.Event(), None, False)
        self.assertEqual(data.msg_calls, [(ROSMsgLibType.ROSPY, 2)])
        self.assertTrue(pub.worker_queue.empty())
        self.assertEqual(rospy.init_node.call_args_list[-1],
                         unittest.mock.call('robotdataprocess_worker__cam_img_2', anonymous=True))
        self.assertEqual(rospy.loginfo.call_args_list, [unittest.mock.call('Worker process /cam/img_2 shutting down...')])


class TestPopMsgWithIndexLock(_RosPublisherLockBase):
    """Locks ``_SingleDataPublisher._pop_msg_with_index``."""

    def test_reorders_and_drops_stale_queue_entries(self):
        """Out-of-order queue items are buffered; items below the target are dropped (shm unlinked)."""
        pub = self._make_pub(_FakeData([1.0, 2.0, 3.0, 4.0, 5.0]))
        stale_shm = self._make_shm(b'zz')
        pub.worker_queue.put((3, 4.0, SimpleNamespace(idx=3), None))
        pub.worker_queue.put((0, 1.0, SimpleNamespace(idx=0), None))
        pub.worker_queue.put((0, 1.0, SimpleNamespace(idx=0), stale_shm))
        pub.worker_queue.put((1, 2.0, SimpleNamespace(idx=1), 'rdp_e_missing_shm'))
        pub.worker_queue.put((2, 3.0, SimpleNamespace(idx=2), None))
        result = pub._pop_msg_with_index(2)
        self.assertEqual((result[0], result[1], result[2].idx), (2, 3.0, 2))
        self.assertEqual(sorted(pub.local_buf.keys()), [3])
        self.assertFalse(self._shm_exists(stale_shm))

    def test_clears_stale_local_buffer_entries(self):
        """Buffered entries below the target are dropped, tolerating vanished shm blocks."""
        pub = self._make_pub(_FakeData([1.0, 2.0, 3.0, 4.0]))
        stale_shm = self._make_shm(b'q')
        pub.local_buf = {0: (1.0, SimpleNamespace(idx=0), stale_shm),
                         1: (2.0, SimpleNamespace(idx=1), 'rdp_e_missing_shm'),
                         2: (3.0, SimpleNamespace(idx=2), None),
                         3: (4.0, SimpleNamespace(idx=3), None)}
        self.assertIsNone(pub._pop_msg_with_index(5))
        self.assertEqual(pub.local_buf, {})
        self.assertFalse(self._shm_exists(stale_shm))

    def test_target_already_buffered_skips_queue(self):
        """When the target is buffered, the queue is not drained and stale buffers stay."""
        pub = self._make_pub(_FakeData([1.0, 2.0, 3.0]))
        pub.local_buf = {0: (1.0, SimpleNamespace(idx=0), None), 2: (3.0, SimpleNamespace(idx=2), None)}
        pub.worker_queue.put((1, 2.0, SimpleNamespace(idx=1), None))
        result = pub._pop_msg_with_index(2)
        self.assertEqual(result[0], 2)
        self.assertEqual(sorted(pub.local_buf.keys()), [0])
        self.assertEqual(pub.worker_queue.qsize(), 1)

    def test_empty_race_breaks_drain(self):
        """``queue.Empty`` after a non-empty check stops draining; missing target gives None."""
        pub = self._make_pub(_FakeData([1.0, 2.0]), hertz=5.0)
        pub.worker_queue = MagicMock()
        pub.worker_queue.empty.return_value = False
        pub.worker_queue.get.side_effect = queue.Empty
        self.assertIsNone(pub._pop_msg_with_index(0))
        pub.worker_queue.get.assert_called_once_with(timeout=0.1)

    def test_shared_memory_reconstruction_errors(self):
        """A vanished shm logs a warning but still returns the msg; other errors log and return None."""
        stats = {TOPIC: {'log_queue': []}}
        pub = self._make_pub(_FakeData([1.0, 2.0]), stats_dict=stats)
        stats[TOPIC]['log_queue'].clear()
        pub.local_buf = {0: (1.0, SimpleNamespace(idx=0, data=b''), 'rdp_e_missing_shm')}
        result = pub._pop_msg_with_index(0)
        self.assertEqual((result[0], result[1], result[2].data), (0, 1.0, b''))
        self.assertEqual(stats[TOPIC]['log_queue'], ['Warning: SHM rdp_e_missing_shm vanished before pop.'])

        pub.local_buf = {1: (2.0, SimpleNamespace(idx=1, data=b''), 'any_name')}
        with patch.object(RosPublisher, 'SharedMemory', side_effect=OSError('boom')):
            self.assertIsNone(pub._pop_msg_with_index(1))
        self.assertEqual(stats[TOPIC]['log_queue'][-1], 'Failed to reconstruct SHM: boom')
        self.assertEqual(pub.local_buf, {})


class TestTimerCallbackLock(_RosPublisherLockBase):
    """Locks the scheduling logic of ``_SingleDataPublisher._timer_callback``."""

    def _timer_pub(self, publish_mode: _SingleDataPublisher.PublishMode = _SingleDataPublisher.PublishMode.PUB_LAST,
                   indices: Optional[List[int]] = None) -> Tuple[_SingleDataPublisher, _FakeData]:
        """Publisher over TIMER_TS (targets 101, 101.5, 102, 103.75, 104, 104.25, 105, 106.5, 107, 108)."""
        data = _FakeData(TIMER_TS)
        pub = self._make_pub(data, publish_mode=publish_mode)
        if indices is None:
            indices = list(range(len(TIMER_TS)))
        self._fill_queue(pub, data, indices)
        return pub, data

    def test_waits_for_target_then_one_publish_per_tick(self):
        """Nothing is published before the target; exactly at the target it is; one per PUB_LAST tick."""
        pub, _ = self._timer_pub()
        self.clock.now = 100.75
        pub._timer_callback()
        self.assertEqual(self._published_indices(pub), [])
        self.assertEqual(pub.next_msg[0], 0)

        self.clock.now = 101.0
        pub._timer_callback()
        self.assertEqual(self._published_indices(pub), [0])
        self.assertEqual(pub.index.value, 1)
        self.assertEqual(pub.next_msg[0], 1)
        self.assertEqual(pub.prev_time, 101.0)

        pub._timer_callback()
        self.assertEqual(self._published_indices(pub), [0])

        self.clock.now = 101.5
        pub._timer_callback()
        self.assertEqual(self._published_indices(pub), [0, 1])
        self.assertEqual(pub.skipped_msgs, 0)
        self.assertEqual(pub._last_pub[1], 10.5)

    def test_now_equal_to_next_target_is_not_behind(self):
        """Being exactly at the next message's target does not count as behind."""
        pub, _ = self._timer_pub()
        self.clock.now = 101.5
        pub._timer_callback()
        self.assertEqual(self._published_indices(pub), [0])
        self.assertEqual(pub.skipped_msgs, 0)
        self.assertEqual(pub._behind_secs_sum, 0.5)

    def test_behind_skips_to_newest_due_message(self):
        """When behind, skip every due message except the newest (ties count as due)."""
        pub, _ = self._timer_pub()
        self.clock.now = 102.0
        pub._timer_callback()
        self.assertEqual(self._published_indices(pub), [2])
        self.assertEqual(pub.skipped_msgs, 2)
        self.assertEqual(pub.index.value, 3)
        self.assertEqual(pub.next_msg[0], 3)
        self.assertEqual(pub._behind_secs_sum, 0.0)
        self.assertEqual(pub._behind_secs_count, 1)
        # NOTE: locks current behaviour; suspected bug: stale idx 1 stays buffered because idx 2 was already buffered
        self.assertEqual(sorted(pub.local_buf.keys()), [1, 4, 5, 6, 7, 8, 9])

        pub._timer_callback()
        self.assertEqual(self._published_indices(pub), [2])

    def test_behind_with_missing_target_message(self):
        """If the skipped-to message is not ready, nothing is published and the old msg is kept."""
        pub, _ = self._timer_pub(indices=[0, 1])
        self.clock.now = 102.0
        pub._timer_callback()
        self.assertEqual(self._published_indices(pub), [])
        self.assertEqual(pub.index.value, 2)
        self.assertEqual(pub.skipped_msgs, 2)
        self.assertEqual(pub.next_msg[0], 0)
        self.assertEqual(pub.local_buf, {})

        # NOTE: locks current behaviour; suspected bug: stale next_msg (idx 0) is published in slot 2
        pub._timer_callback()
        self.assertEqual(self._published_indices(pub), [0])
        self.assertEqual(pub.index.value, 3)
        self.assertIsNone(pub.next_msg)

    def test_restart_when_behind_jumps_and_caps(self):
        """restart_when_behind jumps RESTART_JUMP_MSGS indices, capped at the last index."""
        pub, _ = self._timer_pub()
        pub.restart_when_behind = True
        self.clock.now = 106.0
        pub._timer_callback()
        self.assertEqual(self._published_indices(pub), [])
        self.assertEqual((pub.index.value, pub.skipped_msgs), (5, 5))
        self.assertIsNone(pub.next_msg)

        pub._timer_callback()
        self.assertEqual((pub.index.value, pub.skipped_msgs), (9, 9))
        pub._timer_callback()
        self.assertEqual(self._published_indices(pub), [])

        self.clock.now = 108.0
        pub._timer_callback()
        self.assertEqual(self._published_indices(pub), [9])
        self.assertEqual(pub.index.value, 10)
        self.assertIsNone(pub.next_msg)

    def test_pub_all_drains_backlog_in_order(self):
        """PUB_ALL publishes every due message in one tick, in order, never skipping."""
        pub, _ = self._timer_pub(_SingleDataPublisher.PublishMode.PUB_ALL)
        self.clock.now = 104.0
        pub._timer_callback()
        self.assertEqual(self._published_indices(pub), [0, 1, 2, 3, 4])
        self.assertEqual(pub.index.value, 5)
        self.assertEqual(pub.next_msg[0], 5)
        self.assertEqual(pub.skipped_msgs, 0)
        self.assertEqual(pub._behind_secs_sum, 3.0 + 2.5 + 2.0 + 0.25 + 0.0)

        self.clock.now = 200.0
        pub._timer_callback()
        self.assertEqual(self._published_indices(pub), list(range(10)))
        self.assertIsNone(pub.next_msg)

    def test_pub_all_stops_when_message_not_ready(self):
        """PUB_ALL stops draining when the next message is not yet built."""
        pub, _ = self._timer_pub(_SingleDataPublisher.PublishMode.PUB_ALL, indices=[0, 1])
        self.clock.now = 200.0
        pub._timer_callback()
        self.assertEqual(self._published_indices(pub), [0, 1])
        self.assertEqual(pub.index.value, 2)
        self.assertIsNone(pub.next_msg)

    def test_nothing_ready_returns(self):
        """With an empty queue the tick does nothing."""
        pub, _ = self._timer_pub(indices=[])
        self.clock.now = 200.0
        pub._timer_callback()
        self.assertEqual(self._published_indices(pub), [])
        self.assertIsNone(pub.next_msg)

    def test_out_of_order_timestamps_raise(self):
        """Publishing a timestamp <= the previous one raises after publishing it."""
        data = _FakeData(TIMER_TS)
        pub = self._make_pub(data, publish_mode=_SingleDataPublisher.PublishMode.PUB_ALL)
        self._fill_queue(pub, data, [0, 1], ts_override={1: 10.0})
        self.clock.now = 200.0
        with self.assertRaisesRegex(RuntimeError, '^Published timestamps out of order!$'):
            pub._timer_callback()
        self.assertEqual(self._published_indices(pub), [0, 1])
        self.assertEqual(pub.index.value, 2)

    def test_stats_dict_update_values_and_gate(self):
        """Stats are written only when verbose, after >0.1 s since the last update, with exact values."""
        self.clock.now = -1.0
        data = _FakeData([5.0, 5.5, 6.25])
        stats = {TOPIC: {'log_queue': [], 'progress': 'untouched'}}
        pub = self._make_pub(data, verbose=True, stats_dict=stats)
        self._fill_queue(pub, data, [0, 1, 2])
        init_log = ['robotdataprocess_publisher__cam_img intialized!']

        self.clock.now = 0.1
        pub._timer_callback()
        self.assertEqual(stats[TOPIC], {'log_queue': init_log, 'progress': 'untouched'})
        self.assertEqual(pub.prev_console_update_time, 0.0)

        self.clock.now = 0.75
        pub._timer_callback()
        expected = {"last_update_time": 0.75, "progress": 2, "total": 3, "avg_hz": 2 / 0.75,
                    "avg_behind_secs": (0.0 + 0.1 + 0.25) / 2, "inst_hz": 1.0 / (0.75 - 0.1),
                    "inst_behind_secs": 0.25, "skipped": 0, "log_queue": init_log,
                    "local_buf_size": 1, "worker_queue_size": 0}
        self.assertEqual(stats[TOPIC], expected)
        self.assertEqual(pub.prev_console_update_time, 0.75)

    def test_stats_not_written_when_not_verbose(self):
        """verbose=False never writes stats, however much time has passed."""
        data = _FakeData([5.0, 5.5])
        stats = {TOPIC: {'log_queue': []}}
        pub = self._make_pub(data, verbose=False, stats_dict=stats)
        self._fill_queue(pub, data, [0, 1])
        self.clock.now = 150.0
        pub._timer_callback()
        self.assertEqual(stats, {TOPIC: {'log_queue': ['robotdataprocess_publisher__cam_img intialized!']}})
        self.assertEqual(self._published_indices(pub), [1])

    def test_stats_avg_hz_counts_only_published_messages(self):
        """avg_hz divides published (not skipped) messages by elapsed time."""
        self.clock.now = -1.0
        data = _FakeData([5.0, 5.5, 6.25, 7.0])
        stats = {TOPIC: {'log_queue': []}}
        pub = self._make_pub(data, verbose=True, stats_dict=stats)
        self._fill_queue(pub, data, [0, 1, 2, 3])
        self.clock.now = 0.75
        pub._timer_callback()
        self.assertEqual(self._published_indices(pub), [1])
        self.assertEqual((stats[TOPIC]['progress'], stats[TOPIC]['skipped']), (2, 1))
        self.assertEqual(stats[TOPIC]['avg_hz'], 1 / 0.75)


class TestTimerCallbackFinishLock(_RosPublisherLockBase):
    """Locks the shutdown branch of ``_timer_callback``."""

    def test_rclpy_finish_sequence(self):
        """ROS2: workers stopped/joined, timer cancelled, node destroyed, three log lines."""
        pub = self._make_pub(_FakeData([1.0, 2.0]), num_workers=2)
        pub.index.value = 2
        pub._timer_callback()
        self.assertTrue(pub.stop_event_workers.is_set())
        pub.timer.cancel.assert_called_once_with()
        self.assertEqual([p.join_calls for p in self.procs], [1, 1])
        self.node.destroy_node.assert_called_once_with()
        self.assertTrue(pub._is_finished)
        self.assertEqual(self._ros2_logs()[1:], ['Finished publishing.', 'Waiting for worker processes to finish...',
                                                 'Node destroyed.'])

    def test_rospy_finish_sequence(self):
        """ROS1: workers joined, rospy shut down, three log lines (stop event finishes early)."""
        rospy = self._install_fake_rospy()
        pub = self._make_pub(_FakeData([1.0, 2.0, 3.0]), libtype=ROSMsgLibType.ROSPY)
        rospy.loginfo.reset_mock()
        self.stop_event.set()
        pub._timer_callback()
        self.assertTrue(pub.stop_event_workers.is_set())
        self.assertEqual(self.procs[0].join_calls, 1)
        rospy.signal_shutdown.assert_called_once_with('Node shutdown...')
        self.assertTrue(pub._is_finished)
        logs = [c[0][0] for c in rospy.loginfo.call_args_list]
        self.assertEqual(logs, ['Finished publishing.', 'Waiting for worker processes to finish...', 'Node destroyed.'])

    @unittest.skipIf(os.getenv("SKIP_ROS2_TESTS") == "True", "ROS2 not installed")
    def test_latched_waits_for_stop_event(self):
        """A latched publisher stays alive after its last message until the stop event is set."""
        pub = self._make_pub(_FakeData([1.0]), latched=True)
        pub.index.value = 1
        pub._timer_callback()
        self.assertFalse(pub._is_finished)
        self.assertFalse(pub.stop_event_workers.is_set())
        self.stop_event.set()
        pub._timer_callback()
        self.assertTrue(pub._is_finished)

    def test_other_libtype_finish_falls_through(self):
        """A non-ROS libtype only stops workers and then finds no message."""
        pub = self._make_pub(_FakeData([1.0]), libtype=ROSMsgLibType.ROSBAGS, num_workers=0)
        pub.index.value = 1
        self.assertIsNone(pub._timer_callback())
        self.assertTrue(pub.stop_event_workers.is_set())
        self.assertFalse(pub._is_finished)


class TestPublisherProcessEntryLock(_RosPublisherLockBase):
    """Locks ``_run_ROS1_publisher_process`` and ``_run_ROS2_publisher_process``."""

    def setUp(self):
        super().setUp()
        self.data: SequentialData = SequentialData('f', [1.5, 2.5])
        self.init_calls: List[tuple] = []
        self.created: List[_SingleDataPublisher] = []
        self.finish_on_init: bool = True
        self.init_error: Optional[BaseException] = None
        test_case = self

        # A plain function (not a bound method) so Python passes the new instance as first argument
        def fake_init(pub: _SingleDataPublisher, *args: Any) -> None:
            test_case._fake_init(pub, *args)

        patcher = patch.object(_SingleDataPublisher, '__init__', fake_init)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _fake_init(self, pub: _SingleDataPublisher, *args: Any) -> None:
        """Records constructor arguments instead of building a real publisher."""
        self.init_calls.append(args)
        if self.init_error is not None:
            raise self.init_error
        pub._is_finished = self.finish_on_init
        self.created.append(pub)

    def _start_rclpy(self) -> Any:
        """Initialises rclpy for this test and guarantees shutdown afterwards."""
        rclpy = ModuleImporter.get_module('rclpy')
        if not rclpy.ok():
            rclpy.init()
        self.addCleanup(lambda: rclpy.shutdown() if rclpy.ok() else None)
        return rclpy

    def test_ros1_forwards_args_and_polls_until_finished(self):
        """ROS1 entry forwards every argument positionally and sleeps 0.1 s until finished."""
        rospy = self._install_fake_rospy()
        self.finish_on_init = False
        self.clock.on_sleep = lambda secs: setattr(self.created[0], '_is_finished', True)
        mode = _SingleDataPublisher.PublishMode.PUB_ALL
        RosPublisher._run_ROS1_publisher_process(self.data, '/t', 'Path', 7.0, self.stop_event, True, 4,
                                                 False, None, True, mode)
        self.assertEqual(self.init_calls, [(ROSMsgLibType.ROSPY, None, self.data, '/t', 'Path', 7.0, self.stop_event,
                                            True, 4, False, None, True, mode)])
        self.assertEqual(self.clock.sleeps, [0.1])
        self.assertEqual(rospy.is_shutdown.call_count, 2)

    def test_ros1_defaults_and_shutdown_exit(self):
        """ROS1 entry defaults and exit on rospy shutdown without sleeping."""
        rospy = self._install_fake_rospy()
        rospy.is_shutdown.return_value = True
        self.finish_on_init = False
        RosPublisher._run_ROS1_publisher_process(self.data, '/t', None, 2.0, self.stop_event)
        self.assertEqual(self.init_calls, [(ROSMsgLibType.ROSPY, None, self.data, '/t', None, 2.0, self.stop_event,
                                            False, 1, True, None, False,
                                            _SingleDataPublisher.PublishMode.PUB_LAST)])
        self.assertEqual(self.clock.sleeps, [])

    def test_ros1_exceptions_are_printed(self):
        """Errors (including missing rospy) are printed, not raised."""
        out = io.StringIO()
        with patch.dict(sys.modules, {'rospy': None}), redirect_stdout(out):
            RosPublisher._run_ROS1_publisher_process(self.data, '/missing', None, 2.0, self.stop_event)
        self.assertTrue(out.getvalue().startswith("Exception in publisher for topic '/missing':\nTraceback"))
        self.assertIn('ModuleNotFoundError', out.getvalue())

        self._install_fake_rospy()
        self.init_error = ValueError('boom')
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertIsNone(RosPublisher._run_ROS1_publisher_process(self.data, '/t', None, 2.0, self.stop_event))
        self.assertIn("Exception in publisher for topic '/t':", out.getvalue())
        self.assertTrue(out.getvalue().rstrip().endswith('ValueError: boom'))

    @unittest.skipIf(os.getenv("SKIP_ROS2_TESTS") == "True", "ROS2 not installed")
    def test_ros2_node_name_args_and_spin(self):
        """ROS2 entry creates a named node, forwards args, spins with a 2 s timeout until finished."""
        rclpy = self._start_rclpy()
        mode = _SingleDataPublisher.PublishMode.PUB_ALL
        with patch.object(rclpy, 'spin_once') as spin_once, patch.object(rclpy, 'init') as init:
            RosPublisher._run_ROS2_publisher_process(self.data, '/a/b', 'Path', 3.0, self.stop_event, True, 2,
                                                     False, None, True, mode)
        init.assert_not_called()
        node = self.init_calls[0][1]
        self.addCleanup(node.destroy_node)
        self.assertEqual(node.get_name(), 'robotdataprocess_publisher__a_b')
        self.assertTrue(node.is_finished())
        self.assertEqual(self.init_calls, [(ROSMsgLibType.RCLPY, node, self.data, '/a/b', 'Path', 3.0,
                                            self.stop_event, True, 2, False, None, True, mode)])
        spin_once.assert_called_once_with(node, timeout_sec=2.0)

    @unittest.skipIf(os.getenv("SKIP_ROS2_TESTS") == "True", "ROS2 not installed")
    def test_ros2_inits_rclpy_when_needed_and_exits_when_not_ok(self):
        """rclpy.init runs only when not ok; the spin loop exits once rclpy is no longer ok."""
        rclpy = ModuleImporter.get_module('rclpy')
        self.addCleanup(lambda: rclpy.shutdown() if rclpy.ok() else None)
        real_ok = rclpy.ok
        ok_answers: List[bool] = [False]

        def scripted_ok() -> bool:
            if len(ok_answers) > 0:
                return ok_answers.pop(0)
            return False

        self.finish_on_init = False
        with patch.object(rclpy, 'ok', side_effect=scripted_ok), \
                patch.object(rclpy, 'init', wraps=rclpy.init) as init, \
                patch.object(rclpy, 'spin_once') as spin_once:
            RosPublisher._run_ROS2_publisher_process(self.data, '/c', None, 3.0, self.stop_event)
        init.assert_called_once_with()
        spin_once.assert_not_called()
        self.assertTrue(real_ok())
        self.init_calls[0][1].destroy_node()

    @unittest.skipIf(os.getenv("SKIP_ROS2_TESTS") == "True", "ROS2 not installed")
    def test_ros2_exceptions_are_printed(self):
        """Errors inside the ROS2 entry are printed, not raised."""
        self._start_rclpy()
        self.init_error = RuntimeError('kaput')
        out = io.StringIO()
        with redirect_stdout(out):
            RosPublisher._run_ROS2_publisher_process(self.data, '/z', None, 3.0, self.stop_event)
        self.assertTrue(out.getvalue().startswith("Exception in publisher for topic '/z':\nTraceback"))
        self.assertTrue(out.getvalue().rstrip().endswith('RuntimeError: kaput'))


class TestClockPublisherLock(_RosPublisherLockBase):
    """Locks ``_run_clock_publisher_process`` for ROS1 (fake rospy) and ROS2 (real rclpy, fake spin)."""

    def setUp(self):
        super().setUp()
        self.all_done: threading.Event = threading.Event()
        self.mp_manager: Optional[Any] = None

    def _real_stats(self) -> Any:
        """A real Manager DictProxy (the function is typechecked) seeded with a clock entry."""
        self.mp_manager = multiprocessing.Manager()
        self.addCleanup(self.mp_manager.shutdown)
        stats = self.mp_manager.dict()
        stats['/clock'] = {'last_update_time': 0, 'progress': 0, 'total': 0, 'avg_hz': 0, 'inst_hz': 0}
        return stats

    def _install_fake_clock_msg(self) -> type:
        """Registers a fake ROS1 Clock message class in the ModuleImporter attribute cache."""
        clock_cls = type('FakeClockMsg', (), {'clock': None})
        patcher = patch.dict(ModuleImporter._attr_cache, {'rosgraph_msgs.msg.Clock': clock_cls})
        patcher.start()
        self.addCleanup(patcher.stop)
        return clock_cls

    def test_ros1_sim_time_values_and_stats(self):
        """ROS1: sim time clamps at the ramp-up, then tracks wall time; stats count/avg/inst exact."""
        rospy = self._install_fake_rospy()
        clock_cls = self._install_fake_clock_msg()
        stats = self._real_stats()
        self.clock.monotonic_values = [50.0, 50.5, 51.0, 51.5, 51.5, 53.125, 53.5]

        def finish_after_three(secs: float) -> None:
            if len(self.clock.sleeps) == 3:
                self.all_done.set()

        self.clock.on_sleep = finish_after_three
        RosPublisher._run_clock_publisher_process(ROSMsgLibType.ROSPY, 100.25, self.stop_event, self.all_done, stats)
        rospy.init_node.assert_called_once_with('robotdataprocess_clock_publisher', anonymous=True)
        rospy.Publisher.assert_called_once_with('/clock', clock_cls, queue_size=10)
        published: List[Any] = []
        for call in rospy.Publisher.return_value.publish.call_args_list:
            self.assertIsInstance(call[0][0], clock_cls)
            published.append(call[0][0].clock)
        self.assertEqual(published, [('Time', 100, 250000000), ('Time', 100, 750000000),
                                     ('Time', 102, 375000000)])
        self.assertEqual(self.clock.sleeps, [0.01, 0.01, 0.01])
        self.assertEqual(stats['/clock'], {'last_update_time': 53.5, 'progress': 3, 'total': 0,
                                           'avg_hz': 3 / 2.5, 'inst_hz': 1.0 / 2.0})

    def test_ros1_stats_zero_intervals_and_exit_conditions(self):
        """Zero elapsed/interval give 0 Hz; stop_event and rospy shutdown both end the loop."""
        rospy = self._install_fake_rospy()
        self._install_fake_clock_msg()
        stats = self._real_stats()
        self.clock.monotonic_values = [0.0, 1.0, 1.0]
        self.clock.on_sleep = lambda secs: self.stop_event.set()
        RosPublisher._run_clock_publisher_process(ROSMsgLibType.ROSPY, 7.0, self.stop_event, self.all_done, stats)
        self.assertEqual(stats['/clock']['avg_hz'], 0.0)
        self.assertEqual(stats['/clock']['inst_hz'], 0.0)
        self.assertEqual(stats['/clock']['progress'], 1)

        self.stop_event.clear()
        rospy.is_shutdown.return_value = True
        rospy.Publisher.return_value.publish.reset_mock()
        RosPublisher._run_clock_publisher_process(ROSMsgLibType.ROSPY, 7.0, self.stop_event, self.all_done, None)
        rospy.Publisher.return_value.publish.assert_not_called()

    def test_ros1_without_stats_and_already_done(self):
        """No stats dict: publishing continues without stats; a pre-set all_done publishes nothing."""
        rospy = self._install_fake_rospy()
        self._install_fake_clock_msg()
        self.clock.monotonic_values = [10.0, 11.5]
        self.clock.on_sleep = lambda secs: self.all_done.set()
        RosPublisher._run_clock_publisher_process(ROSMsgLibType.ROSPY, 0.0, self.stop_event, self.all_done)
        self.assertEqual(rospy.Publisher.return_value.publish.call_args[0][0].clock, ('Time', 0, 500000000))
        rospy.Publisher.return_value.publish.reset_mock()
        RosPublisher._run_clock_publisher_process(ROSMsgLibType.ROSPY, 0.0, self.stop_event, self.all_done)
        rospy.Publisher.return_value.publish.assert_not_called()

        # Nanoseconds are truncated, not rounded: (100.1 - 100) * 1e9 = 99999999.99999943
        self.all_done.clear()
        self.clock.monotonic_values = [10.0, 10.5]
        RosPublisher._run_clock_publisher_process(ROSMsgLibType.ROSPY, 100.1, self.stop_event, self.all_done)
        self.assertEqual(rospy.Publisher.return_value.publish.call_args[0][0].clock, ('Time', 100, 99999999))

    def test_ros1_exception_printed_and_other_libtype_noop(self):
        """Errors are printed; a non-ROS libtype does nothing."""
        rospy = self._install_fake_rospy()
        self._install_fake_clock_msg()
        rospy.init_node.side_effect = RuntimeError('no master')
        out = io.StringIO()
        with redirect_stdout(out):
            RosPublisher._run_clock_publisher_process(ROSMsgLibType.ROSPY, 0.0, self.stop_event, self.all_done)
        self.assertTrue(out.getvalue().startswith('Exception in clock publisher:\nTraceback'))
        self.assertTrue(out.getvalue().rstrip().endswith('RuntimeError: no master'))

        out = io.StringIO()
        with redirect_stdout(out):
            RosPublisher._run_clock_publisher_process(ROSMsgLibType.ROSBAGS, 0.0, self.stop_event, self.all_done)
        self.assertEqual(out.getvalue(), '')

    @unittest.skipIf(os.getenv("SKIP_ROS2_TESTS") == "True", "ROS2 not installed")
    def test_ros2_clock_messages_timer_and_finish(self):
        """ROS2: steady 100 Hz timer on /clock, exact sec/nanosec, timer cancelled when done."""
        rclpy = ModuleImporter.get_module('rclpy')
        clock_type = ModuleImporter.get_module_attribute('rclpy.clock', 'ClockType')
        ros2_clock_msg = ModuleImporter.get_module_attribute('rosgraph_msgs.msg', 'Clock')
        self.addCleanup(lambda: rclpy.shutdown() if rclpy.ok() else None)
        stats = self._real_stats()
        self.clock.monotonic_values = [20.0, 21.25, 21.25, 22.0, 22.5]
        seen: Dict[str, Any] = {}
        spins: List[float] = []

        def fake_spin(node: Any, timeout_sec: float) -> None:
            spins.append(timeout_sec)
            if 'pub' not in seen:
                seen['node'] = node
                seen['topic'] = node._pub.topic_name
                seen['period'] = node._timer.timer_period_ns
                seen['clock_type'] = node._timer.clock.clock_type
                seen['pub'] = MagicMock()
                node._pub = seen['pub']
            if len(spins) == 3:
                self.all_done.set()
            node._cb()

        with patch.object(rclpy, 'spin_once', side_effect=fake_spin):
            RosPublisher._run_clock_publisher_process(ROSMsgLibType.RCLPY, 5.5, self.stop_event, self.all_done, stats)
        self.assertEqual(seen['node'].get_name(), 'robotdataprocess_clock_publisher')
        self.assertEqual(seen['topic'], '/clock')
        self.assertEqual(seen['period'], 10000000)
        self.assertEqual(seen['clock_type'], clock_type.STEADY_TIME)
        self.assertEqual(spins, [0.1, 0.1, 0.1])
        stamps: List[Tuple[int, int]] = []
        for call in seen['pub'].publish.call_args_list:
            self.assertIsInstance(call[0][0], ros2_clock_msg)
            stamps.append((call[0][0].clock.sec, call[0][0].clock.nanosec))
        self.assertEqual(stamps, [(5, 750000000), (6, 500000000)])
        self.assertTrue(seen['node']._timer.is_canceled())
        self.assertEqual(stats['/clock']['progress'], 2)
        self.assertEqual(stats['/clock']['avg_hz'], 2 / 1.5)
        self.assertEqual(stats['/clock']['inst_hz'], 1.0 / 1.25)
        seen['node'].destroy_node()

    @unittest.skipIf(os.getenv("SKIP_ROS2_TESTS") == "True", "ROS2 not installed")
    def test_ros2_reuses_initialised_rclpy_and_stops_immediately(self):
        """ROS2: no second rclpy.init when already ok; a pre-set stop event publishes nothing."""
        rclpy = ModuleImporter.get_module('rclpy')
        if not rclpy.ok():
            rclpy.init()
        self.addCleanup(lambda: rclpy.shutdown() if rclpy.ok() else None)
        self.stop_event.set()
        nodes: List[Any] = []

        def fake_spin(node: Any, timeout_sec: float) -> None:
            nodes.append(node)
            node._pub = MagicMock()
            node._cb()

        with patch.object(rclpy, 'spin_once', side_effect=fake_spin), patch.object(rclpy, 'init') as init:
            RosPublisher._run_clock_publisher_process(ROSMsgLibType.RCLPY, 1.0, self.stop_event, self.all_done)
        init.assert_not_called()
        self.assertEqual(len(nodes), 1)
        nodes[0]._pub.publish.assert_not_called()
        self.assertTrue(nodes[0]._timer.is_canceled())
        nodes[0].destroy_node()


class TestPublishDataMultiprocessLock(_RosPublisherLockBase):
    """Locks ``publish_data_ROS_multiprocess`` orchestration with fake processes."""

    def setUp(self):
        super().setUp()
        self.live: Optional[_FakeLive] = None
        self.events: List[Tuple[str, str, bool]] = []
        patcher = patch.object(RosPublisher, 'Live', side_effect=self._make_live)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _make_live(self, renderable: Table, refresh_per_second: int, screen: bool) -> _FakeLive:
        """Creates and remembers the fake Live display."""
        self.live = _FakeLive(renderable, refresh_per_second, screen)
        return self.live

    def _record_join(self, proc: _FakeProcess) -> None:
        """Records (join, topic, flag): stop_event state for publishers, all_done state for the clock."""
        if proc.target is RosPublisher._run_clock_publisher_process:
            self.events.append(('join', '/clock', proc.args[3].is_set()))
        else:
            self.events.append(('join', proc.args[1], proc.args[4].is_set()))

    @staticmethod
    def _render_rows(table: Table) -> Dict[str, List[str]]:
        """Renders a dashboard table to plain text and returns its cells keyed by topic."""
        buf = io.StringIO()
        Console(file=buf, width=300, color_system=None, force_terminal=False).print(table)
        rows: Dict[str, List[str]] = {}
        for line in buf.getvalue().splitlines():
            cells = [c.strip() for c in line.split('│')]
            if len(cells) == 11:
                rows[cells[2]] = cells[1:-1]
        return rows

    def test_length_assertions(self):
        """Each per-topic list length is validated with its message (data_hz is not validated)."""
        data = [SequentialData('f', [1.0]), SequentialData('f', [2.0])]
        cases = [(['/a'], [None, None], [1, 1], None, None, 'First four arguments need to have the same length!'),
                 (['/a', '/b'], [None], [1, 1], None, None, 'First four arguments need to have the same length!'),
                 (['/a', '/b'], [None, None], [1], None, None, 'First four arguments need to have the same length!'),
                 (['/a', '/b'], [None, None], [1, 1], [True], None,
                  'data_latched must have the same length as data_list!'),
                 (['/a', '/b'], [None, None], [1, 1], None, [_SingleDataPublisher.PublishMode.PUB_ALL],
                  'data_publish_mode must have the same length as data_list!')]
        for topics, types, workers, latched, modes, message in cases:
            with self.assertRaisesRegex(AssertionError, '^' + message + '$'):
                RosPublisher.publish_data_ROS_multiprocess(data, topics, types, [1.0, 1.0], workers,
                                                           ROSMsgLibType.RCLPY, False, False,
                                                           data_latched=latched, data_publish_mode=modes)
        self.assertEqual(self.procs, [])

        # NOTE: locks current behaviour; suspected bug: a short data_hz silently drops topics via zip
        RosPublisher.publish_data_ROS_multiprocess(data, ['/a', '/b'], [None, None], [1.0], [1, 1],
                                                   ROSMsgLibType.RCLPY, False, False)
        self.assertEqual(len(self.procs), 1)

    def test_non_verbose_defaults_process_args_and_join_order(self):
        """Defaults (latched iff 1 msg, PUB_LAST), exact process args, stats init, join ordering."""
        single = SequentialData('f', [4.0])
        multi = SequentialData('f', [3.0, 3.5])
        self.on_spawn = lambda p: setattr(p, 'on_join', self._record_join)
        RosPublisher.publish_data_ROS_multiprocess([single, multi], ['/tf_static', '/odom'], [None, 'Path'],
                                                   [1.0, 20.0], [1, 3], ROSMsgLibType.RCLPY, False, False,
                                                   0.0, True)
        self.assertEqual(self.clock.sleeps, [])
        stats = self.manager.dicts[0]
        last = _SingleDataPublisher.PublishMode.PUB_LAST
        expected_args = [(single, '/tf_static', None, 1.0, True, 1, False, stats, True, last),
                         (multi, '/odom', 'Path', 20.0, True, 3, False, stats, False, last)]
        for proc, expected in zip(self.procs, expected_args):
            self.assertIs(proc.target, RosPublisher._run_ROS2_publisher_process)
            self.assertEqual(proc.args[:4], expected[:4])
            self.assertEqual(proc.args[5:], expected[4:])
            self.assertTrue(proc.started)
        self.assertIs(self.procs[0].args[4], self.procs[1].args[4])
        self.assertEqual(list(stats.keys()), ['/tf_static', '/odom'])
        for topic in stats:
            self.assertEqual(stats[topic], {"last_update_time": 0, "progress": 0, "total": 0, "avg_hz": 0,
                                            "avg_behind_secs": 0, "inst_hz": 0, "inst_behind_secs": 0,
                                            "skipped": 0, "log_queue": [], 'local_buf_size': 0,
                                            'worker_queue_size': 0})
        self.assertEqual(self.events, [('join', '/odom', False), ('join', '/tf_static', True)])
        self.assertEqual(self.manager.shutdown_calls, 1)

    def test_explicit_latched_modes_delay_ros1_and_clock(self):
        """Explicit flags are forwarded, delay sleeps, ROS1 target, clock starts at the min first stamp."""
        first = SequentialData('f', [5.5, 6.0])
        second = SequentialData('f', [2.25, 9.0])
        self.on_spawn = lambda p: setattr(p, 'on_join', self._record_join)
        modes = [_SingleDataPublisher.PublishMode.PUB_ALL, _SingleDataPublisher.PublishMode.PUB_LAST]
        RosPublisher.publish_data_ROS_multiprocess([first, second], ['/a', '/b'], [None, None], [1.0, 2.0],
                                                   [1, 1], ROSMsgLibType.ROSPY, True, False, 0.5,
                                                   publish_clock=True, data_latched=[False, True],
                                                   data_publish_mode=modes)
        self.assertEqual(self.clock.sleeps, [0.5])
        self.assertEqual([p.target for p in self.procs[:2]], [RosPublisher._run_ROS1_publisher_process] * 2)
        self.assertEqual([(p.args[9], p.args[10]) for p in self.procs[:2]], [(False, modes[0]), (True, modes[1])])
        self.assertEqual([p.args[5] for p in self.procs[:2]], [False, False])
        clock_proc = self.procs[2]
        self.assertIs(clock_proc.target, RosPublisher._run_clock_publisher_process)
        self.assertEqual(clock_proc.args[0:2], (ROSMsgLibType.ROSPY, 2.25))
        self.assertIs(clock_proc.args[2], self.procs[0].args[4])
        self.assertIs(clock_proc.args[4], self.manager.dicts[0])
        self.assertEqual(list(self.manager.dicts[0].keys()), ['/a', '/b', '/clock'])
        self.assertEqual(self.events, [('join', '/a', False), ('join', '/b', True), ('join', '/clock', True)])

    def test_keyboard_interrupt_joins_everything(self):
        """A KeyboardInterrupt while waiting stops and joins every publisher, then the clock."""
        data = [SequentialData('f', [1.0, 2.0]), SequentialData('f', [1.0, 3.0]), SequentialData('f', [1.0])]

        def interrupt_first_join(proc: _FakeProcess) -> None:
            self._record_join(proc)
            if len(self.events) == 1:
                raise KeyboardInterrupt()

        self.on_spawn = lambda p: setattr(p, 'on_join', interrupt_first_join)
        RosPublisher.publish_data_ROS_multiprocess(data, ['/a', '/b', '/s'], [None, None, None], [1.0, 1.0, 1.0],
                                                   [1, 1, 1], ROSMsgLibType.RCLPY, False, False, publish_clock=True)
        self.assertEqual(self.procs[2].args[9], True)
        self.assertEqual(self.events, [('join', '/a', False), ('join', '/a', True), ('join', '/b', True),
                                       ('join', '/s', True), ('join', '/clock', True)])
        self.assertEqual(self.manager.shutdown_calls, 1)

    @unittest.skipIf(os.getenv("SKIP_ROS2_TESTS") == "True", "ROS2 not installed")
    def test_shutdown_handling_per_libtype(self):
        """ROS2 shuts rclpy down only if ok; ROS1 does nothing; other libtypes raise."""
        rclpy = ModuleImporter.get_module('rclpy')
        data = [SequentialData('f', [1.0, 2.0])]
        for ok_value, expected_calls, expected_out in [(True, 1, '✓ ROS2 shutdown complete.\n'), (False, 0, '')]:
            out = io.StringIO()
            with patch.object(rclpy, 'ok', return_value=ok_value), patch.object(rclpy, 'shutdown') as shutdown, \
                    redirect_stdout(out):
                RosPublisher.publish_data_ROS_multiprocess(data, ['/a'], [None], [1.0], [1], ROSMsgLibType.RCLPY,
                                                           True, False)
            self.assertEqual(shutdown.call_count, expected_calls)
            self.assertEqual(out.getvalue(), expected_out)

        with patch.object(rclpy, 'shutdown') as shutdown:
            RosPublisher.publish_data_ROS_multiprocess(data, ['/a'], [None], [1.0], [1], ROSMsgLibType.ROSPY,
                                                       True, False)
            RosPublisher.publish_data_ROS_multiprocess(data, ['/a'], [None], [1.0], [1], ROSMsgLibType.RCLPY,
                                                       False, False)
        shutdown.assert_not_called()

        with self.assertRaisesRegex(NotImplementedError,
                                    '^Unsupported ROSMsgLibType ROSMsgLibType.ROSBAGS for shutdown_ros parameter!$'):
            RosPublisher.publish_data_ROS_multiprocess([], [], [], [], [], ROSMsgLibType.ROSBAGS, True, False)
        RosPublisher.publish_data_ROS_multiprocess([], [], [], [], [], ROSMsgLibType.ROSBAGS, False, False)

        # NOTE: locks current behaviour; suspected bug: non-ROS libtype leaves pub_proc_func unbound
        with self.assertRaises(UnboundLocalError):
            RosPublisher.publish_data_ROS_multiprocess(data, ['/a'], [None], [1.0], [1], ROSMsgLibType.ROSBAGS,
                                                       False, False)

    def test_verbose_dashboard_statuses_formatting_and_logs(self):
        """Dashboard statuses (incl. 0.3 s boundary), unit formatting, row styles and log draining."""
        self.clock.now = 0.3
        data = [SequentialData('f', [1.0, 2.0]), SequentialData('f', [1.0, 2.0]),
                SequentialData('f', [1.0, 2.0]), SequentialData('f', [1.0])]
        topics = ['/a', '/b', '/d', '/c']
        values = {'/a': {'last_update_time': 0.0625, 'progress': 3, 'total': 5, 'avg_hz': 12.34, 'inst_hz': 7.06,
                         'avg_behind_secs': 1.0, 'inst_behind_secs': 0.001, 'skipped': 2, 'local_buf_size': 4,
                         'worker_queue_size': 6},
                  '/b': {'progress': 5, 'total': 5, 'avg_behind_secs': -2.5, 'inst_behind_secs': 0.000999},
                  '/d': {'progress': 4, 'total': 5, 'inst_behind_secs': -0.0015},
                  '/c': {'last_update_time': 0.0}}

        def configure(proc: _FakeProcess) -> None:
            proc.on_join = self._record_join
            if proc.target is RosPublisher._run_clock_publisher_process:
                return
            topic = proc.args[1]
            stats = proc.args[8]
            stats[topic].update(values[topic])
            proc.alive = topic in ['/a', '/c']
            if topic == '/a':
                stats[topic]['log_queue'].extend(['hello', 'world'])
            if topic == '/c':
                stats[topic]['log_queue'].append('late')

        def finish_a(secs: float) -> None:
            self.procs[0].alive = False
            self.manager.dicts[0]['/a']['progress'] = 5

        self.on_spawn = configure
        self.clock.on_sleep = finish_a
        RosPublisher.publish_data_ROS_multiprocess(data, topics, [None] * 4, [1.0] * 4, [1] * 4,
                                                   ROSMsgLibType.RCLPY, False, True, publish_clock=True)
        self.assertEqual((self.live.refresh_per_second, self.live.screen), (10, False))
        self.assertEqual(len(self.live.tables), 3)
        self.assertEqual(self.clock.sleeps, [0.1])
        prints = self.live.console.print.call_args_list
        self.assertEqual(prints, [unittest.mock.call('[/a] hello', markup=False, style=''),
                                  unittest.mock.call('[/a] world', markup=False, style=''),
                                  unittest.mock.call('[/c] late', markup=False, style='')])
        self.assertEqual(self.manager.dicts[0]['/a']['log_queue'], [])
        self.assertEqual(self.manager.dicts[0]['/c']['log_queue'], [])

        first = self._render_rows(self.live.tables[0])
        self.assertEqual(first['/a'], ['RUNNING', '/a', '3/5', '12.3', '7.1', '1.000s', '1.000ms', '2', '4/∞ | 6/20'])
        self.assertEqual(first['/b'], ['FINISHED', '/b', '5/5', '0.0', '0.0', '-2.500s', '999000ns', '0', '0/∞ | 0/20'])
        self.assertEqual(first['/d'], ['STOPPED', '/d', '4/5', '0.0', '0.0', '0ns', '-1.500ms', '0', '0/∞ | 0/20'])
        self.assertEqual(first['/c'][0], 'UNRESPONSIVE')
        self.assertEqual(first['/clock'][0], 'STOPPED')
        self.assertEqual([row.style for row in self.live.tables[0].rows], [None, None, None, 'grey50', None])

        final = self._render_rows(self.live.tables[2])
        self.assertEqual(final['/a'][0:3], ['FINISHED', '/a', '5/5'])
        self.assertEqual(final['/c'][0], 'STOPPED')
        self.assertEqual(self.events, [('join', '/a', False), ('join', '/b', False), ('join', '/d', False),
                                       ('join', '/c', True), ('join', '/clock', True)])

    def test_verbose_dashboard_title_and_columns(self):
        """The dashboard table title and column headers are fixed."""
        RosPublisher.publish_data_ROS_multiprocess([SequentialData('f', [1.0, 2.0])], ['/a'], [None], [1.0], [1],
                                                   ROSMsgLibType.RCLPY, False, True)
        table = self.live.tables[0]
        self.assertEqual(table.title, 'ROS Publisher Dashboard')
        self.assertEqual([c.header for c in table.columns],
                         ['Status', 'Topic', 'Progress', 'Avg Hz', 'Inst Hz', 'Avg Behind', 'Inst Behind',
                          'Skipped Msgs', 'Buffer Sizes'])
        self.assertEqual(len(self.live.tables), 2)


if __name__ == "__main__":
    unittest.main()
