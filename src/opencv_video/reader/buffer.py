from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Iterator

from ..types import BGRFrame


class FrameBuffer:
    """
    Buffers (frame_id, frame) from a frame iterator in a background thread.

    Consumes an iterator produced by the given factory and keeps up to
    `queue_size` of its items. Callers iterate via __iter__ / __next__ and get
    (frame_id, BGRFrame). Call release() when done to stop the producer.
    """

    def __init__(
        self,
        frame_iterator_factory: Callable[[], Iterator[tuple[int, BGRFrame]]],
        queue_size: int = 2,
    ) -> None:
        """
        Create a buffer that has not started its producer yet.

        Parameters
        ----------
        frame_iterator_factory : callable
            No-arg callable that returns an iterator yielding (frame_id, frame).
        queue_size : int
            Max number of buffered frames; zero or less means no limit.
        """
        self._frame_iterator_factory: Callable[[], Iterator[tuple[int, BGRFrame]]] = (
            frame_iterator_factory
        )
        self._queue_size: int = queue_size
        # Guards the fields below, and is notified whenever one of them changes.
        self._changed: threading.Condition = threading.Condition()
        self._frames: deque[tuple[int, BGRFrame]] = deque()
        self._is_finished: bool = True
        self._is_stopped: bool = True
        self._producer_thread: threading.Thread | None = None

    def _producer_loop(self) -> None:
        try:
            for item in self._frame_iterator_factory():
                if not self._put(item):
                    return
        finally:
            with self._changed:
                self._is_finished = True
                self._changed.notify_all()

    def _put(self, item: tuple[int, BGRFrame]) -> bool:
        """
        Store one item, waiting for room.

        Parameters
        ----------
        item : tuple[int, BGRFrame]
            The frame id and the frame.

        Returns
        -------
        bool
            False when the buffer was released, so production must end.
        """
        with self._changed:
            _ = self._changed.wait_for(lambda: self._is_stopped or self._has_room())
            if self._is_stopped:
                return False
            self._frames.append(item)
            self._changed.notify_all()
            return True

    def _has_room(self) -> bool:
        return self._queue_size <= 0 or len(self._frames) < self._queue_size

    def start(self) -> None:
        """Start the producer thread. Idempotent if already started."""
        if self.is_running():
            return
        self._frames.clear()
        self._is_finished = False
        self._is_stopped = False
        self._producer_thread = threading.Thread(
            target=self._producer_loop, daemon=True
        )
        self._producer_thread.start()

    def release(self) -> None:
        """
        Stop the producer thread, wait for it and drop the buffered frames.

        The wait lasts at most for the frame being read, so the capture the producer
        reads can be used or released afterwards.
        """
        with self._changed:
            self._is_stopped = True
            self._frames.clear()
            self._changed.notify_all()
        if self._producer_thread is not None:
            self._producer_thread.join()
            self._producer_thread = None

    def is_running(self) -> bool:
        """Return True if the producer thread is running."""
        return self._producer_thread is not None and self._producer_thread.is_alive()

    @property
    def is_exhausted(self) -> bool:
        """Whether the stream has ended and every buffered frame was taken."""
        with self._changed:
            return len(self._frames) == 0 and (self._is_finished or self._is_stopped)

    def __iter__(self) -> FrameBuffer:
        self.start()
        return self

    def __next__(self) -> tuple[int, BGRFrame]:
        with self._changed:
            _ = self._changed.wait_for(
                lambda: len(self._frames) > 0 or self._is_finished or self._is_stopped
            )
            if len(self._frames) == 0:
                raise StopIteration
            item = self._frames.popleft()
            self._changed.notify_all()
            return item
