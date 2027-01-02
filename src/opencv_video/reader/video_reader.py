from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from types import TracebackType

import cv2
from typing_extensions import override

from ..types import BGRFrame
from .buffer import FrameBuffer
from .frame_cursor import FrameCursor
from .frame_iterator import VideoFrameIterator
from .positioned_capture import PositionedCapture
from .utils import EXTRACT_SEEK_THRESHOLD


@dataclass
class VideoReader:
    """
    VideoReader is the reader for the video.

    Parameters
    ----------
    video_path : str
        Path to the video file.
    iter_start_frame : int, optional
        The frame number to start reading from (default is 0).
    freq : int, optional
        The step size for frame iteration (default is 1).
    freq_th : int, optional
        Threshold for freq; when freq > freq_th, seek-based read is used (default is 10).
    use_queue : bool, optional
        If True, prefetch frames in a background thread (default is False).
    queue_size : int, optional
        Max size of the prefetch queue when use_queue is True (default is 2).

    Attributes
    ----------
    video_path: str
        The path to the video file.
    iter_start_frame: int
        The frame number to start reading from.
    freq: int
        The step size for frame iteration.
    cap: cv2.VideoCapture
        The video capture object. Moving it directly disturbs the reader.
    total_frame: int
        The total number of frames in the video.
    use_queue: bool
        If True, frames are prefetched in a background thread and consumed from a queue.
    queue_size: int
        Max number of frames to prefetch when use_queue is True.
    freq_th: int
        Threshold for freq; above this value, seek-based read is used instead of loop.
    _next_impl: Callable[[], BGRFrame]
        Bound implementation for __next__ (either _next_from_queue or _next_from_cap).
    """

    video_path: str
    iter_start_frame: int = 0
    freq: int = 1
    freq_th: int = 10
    use_queue: bool = False
    queue_size: int = 2

    cap: cv2.VideoCapture = field(init=False)
    total_frame: int = field(init=False)
    _capture: PositionedCapture = field(init=False)
    _cursor: FrameCursor = field(init=False)
    _buffer: FrameBuffer | None = field(init=False, default=None)
    _current_frame_id_queue: int | None = field(init=False, default=None)
    _current_iterator: VideoFrameIterator | None = field(init=False, default=None)
    _next_impl: Callable[[], BGRFrame] = field(init=False)

    def __post_init__(self) -> None:
        """
        Initialize the VideoReader (open video, set reader function, etc.).

        Raises
        ------
        FileNotFoundError
            If the video file does not exist.
        ValueError
            If the video file cannot be opened.
        """
        if not os.path.exists(self.video_path):
            raise FileNotFoundError(
                f"Error: The video file does not exist: {self.video_path}"
            )

        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Error: Failed to open the video file: {self.video_path}")

        self.total_frame = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._capture = PositionedCapture(self.cap)
        self._cursor = FrameCursor(self._capture, self)
        self._next_impl = self._next_from_cap

    def define_frame_reader_function(
        self,
    ) -> Callable[[], tuple[bool, BGRFrame | None]]:
        """
        Define the function to read the next frame.

        Returns a bound callable that reads the next frame of self.cap without advancing.

        Returns
        -------
        Callable[[], tuple[bool, BGRFrame | None]]
            The function to read the next frame.
        """

        def read_next_frame() -> tuple[bool, BGRFrame | None]:
            frame = self._cursor.read_current()
            return frame is not None, frame

        return read_next_frame

    def _next_from_queue(self) -> BGRFrame:
        """Get next frame from buffer. Used when use_queue is True."""
        buffer = self._buffer
        if buffer is None:
            raise StopIteration
        frame_id, frame = buffer.__next__()
        self._current_frame_id_queue = frame_id
        return frame

    def _next_from_cap(self) -> BGRFrame:
        """Get next frame from VideoCapture. Used when use_queue is False."""
        item = self._cursor.read_next()
        if item is None:
            raise StopIteration
        _, frame = item
        return frame

    def _iterate_frames(self) -> Iterator[tuple[int, BGRFrame]]:
        """
        Yield (frame_id, frame) from self.cap, starting at iter_start_frame.

        Returns
        -------
        Iterator[tuple[int, BGRFrame]]
            An iterator yielding (frame_id, frame).
        """
        cursor = FrameCursor(self._capture, self)
        while (item := cursor.read_next()) is not None:
            yield item

    def _stop_buffer(self) -> None:
        """Stop the frame buffer if used. No-op otherwise."""
        if self._buffer is not None:
            self._buffer.release()
            self._buffer = None

    @property
    def is_reach_end_of_video(self) -> bool:
        """Whether iteration has moved past the last frame."""
        if self._current_iterator is not None and not self.use_queue:
            return self._current_iterator.is_reach_end_of_video
        if self._buffer is not None:
            # The producer reads ahead, so the end is told from the frames taken.
            last_frame_id = self._current_frame_id_queue
            next_frame_id = (
                self.iter_start_frame
                if last_frame_id is None
                else last_frame_id + self.freq
            )
            return self._buffer.is_exhausted or 0 < self.total_frame <= next_frame_id
        return self._cursor.is_at_end

    def extract_frame(
        self,
        frame_number: int,
    ) -> BGRFrame:
        """
        Extract a specific frame from the video.

        When use_queue is True, uses a temporary VideoCapture so it is safe to call during iteration.
        Otherwise, it seeks, or reads on when the target is within
        EXTRACT_SEEK_THRESHOLD frames after the position of the capture. Iteration
        continues where it was afterwards.

        Parameters
        ----------
        frame_number : int
            The frame number to extract.

        Returns
        -------
        BGRFrame
            The extracted frame.

        Raises
        ------
        ValueError
            If the frame could not be read.
        """
        if self.use_queue and self._buffer is not None and self._buffer.is_running():
            capture = PositionedCapture(cv2.VideoCapture(self.video_path))
            try:
                frame = capture.read_at(frame_number)
            finally:
                capture.release()
        else:
            frame = self._capture.read_at(
                frame_number, max_read_distance=EXTRACT_SEEK_THRESHOLD - 1
            )
        if frame is None:
            raise ValueError(
                f"Failed to read frame {frame_number} from {self.video_path}"
            )
        return frame

    def __iter__(self) -> Iterator[BGRFrame]:
        """
        Reset the video position to iter_start_frame and return an iterator over frames.

        When use_queue is True, returns self (buffer feeds frames). When use_queue is False,
        returns a dedicated VideoFrameIterator so nested loops over the same reader are safe.

        Returns
        -------
        Iterator[BGRFrame]
            Iterator yielding frames sequentially from the iter_start_frame.
        """
        self._current_frame_id_queue = None
        if self.use_queue:
            self._stop_buffer()
            self._buffer = FrameBuffer(
                self._iterate_frames,
                queue_size=self.queue_size,
            )
            self._buffer.start()
            self._next_impl = self._next_from_queue
            self._current_iterator = None
            return self
        # use_queue=False: return a dedicated iterator so nested loops are safe.
        # A previous iterator may still be in use by an outer loop, so it is not
        # released here; it releases its capture when garbage-collected.
        self._current_iterator = VideoFrameIterator(self)
        return self._current_iterator

    def __len__(self) -> int:
        """
        Return the total number of frames in the video.

        The count comes from the capture metadata and may be inaccurate for
        some files; iteration ends where a read fails.

        Returns
        -------
        int
            Total number of frames in the video.
        """
        return self.total_frame

    def __next__(self) -> BGRFrame:
        """
        Retrieve the next frame in the video, based on the specified frequency.

        When use_queue=False, delegates to the current VideoFrameIterator if one exists,
        so that next(reader) and next(iter(reader)) stay in sync.

        Returns
        -------
        BGRFrame
            The next frame as a NumPy array.

        Raises
        ------
        StopIteration
            When the video reaches the end.
        """
        if self._current_iterator is not None and not self.use_queue:
            return self._current_iterator.__next__()
        return self._next_impl()

    def skip(self) -> None:
        """
        Advance past the next frame without decoding it.

        Relies on `total_frame` up to that count, and tries to read beyond it.

        Only cheaper than decoding when `use_queue` is False: the background
        prefetch buffer decodes ahead of consumption regardless of whether
        anything reads its result, so there is nothing to skip there and this
        falls back to reading (and discarding) a frame the same as `__next__`.

        Raises
        ------
        StopIteration: If the current position is past the last frame.
        """
        if self.use_queue:
            _ = self.__next__()
            return
        if self._current_iterator is not None:
            self._current_iterator.skip()
            return
        if not self._cursor.skip():
            raise StopIteration

    def release(self) -> None:
        """
        Releases the video file and stops the frame buffer if running.
        """
        self._stop_buffer()
        if self._current_iterator is not None:
            self._current_iterator.release()
            self._current_iterator = None
        self._capture.release()

    @property
    def frame_id(self) -> int:
        """
        Returns the current frame id (last yielded when using queue).

        Returns
        -------
        int
            Current frame id.
            When use_queue is True, returns the frame id of the last frame yielded from the queue.
            Otherwise, POS_FRAMES - 1 (next frame to be read).
        """
        if self.use_queue and self._current_frame_id_queue is not None:
            return self._current_frame_id_queue
        if self._current_iterator is not None and not self.use_queue:
            return self._current_iterator.frame_id
        return int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.release()

    @override
    def __str__(self) -> str:
        return (
            f"VideoReader(video_path={self.video_path}, total_frame={self.total_frame})"
        )
