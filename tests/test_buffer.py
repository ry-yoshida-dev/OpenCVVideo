import threading
import time
from collections.abc import Iterator

import numpy as np
import pytest

from opencv_video import BGRFrame
from opencv_video.reader.buffer import FrameBuffer

FRAME: BGRFrame = np.zeros((2, 2, 3), dtype=np.uint8)


def endless() -> Iterator[tuple[int, BGRFrame]]:
    frame_id = 0
    while True:
        yield frame_id, FRAME
        frame_id += 1


def wait_until_full(buffer: FrameBuffer, thread_count: int) -> None:
    """Give the producer time to fill the buffer and wait for room."""
    time.sleep(0.05)
    assert buffer.is_running()
    assert threading.active_count() == thread_count + 1


def test_release_stops_a_producer_waiting_for_room() -> None:
    thread_count = threading.active_count()
    buffer = FrameBuffer(endless, queue_size=1)
    buffer.start()
    assert next(buffer)[0] == 0
    wait_until_full(buffer, thread_count)
    started_at = time.monotonic()
    buffer.release()
    assert time.monotonic() - started_at < 1.0
    assert threading.active_count() == thread_count
    with pytest.raises(StopIteration):
        _ = next(buffer)
    buffer.release()


def test_release_wakes_a_consumer_waiting_for_a_frame() -> None:
    is_released = threading.Event()

    def stalled() -> Iterator[tuple[int, BGRFrame]]:
        _ = is_released.wait(timeout=5.0)
        yield 0, FRAME

    buffer = FrameBuffer(stalled)
    buffer.start()
    taken: list[tuple[int, BGRFrame] | None] = []
    consumer = threading.Thread(target=lambda: taken.append(next(buffer, None)))
    consumer.start()
    releaser = threading.Thread(target=buffer.release)
    releaser.start()
    consumer.join(timeout=3.0)
    is_consumer_done = not consumer.is_alive()
    is_released.set()
    releaser.join()
    assert is_consumer_done
    assert taken == [None]


def test_can_start_again_after_release() -> None:
    buffer = FrameBuffer(endless, queue_size=3)
    buffer.start()
    buffer.release()
    buffer.start()
    assert [next(buffer)[0] for _ in range(5)] == [0, 1, 2, 3, 4]
    buffer.release()
