from __future__ import annotations

from collections.abc import Iterator

import cv2
from typing_extensions import override

from ..types import BGRFrame
from .frame_cursor import FrameCursor
from .iteration_settings import FrameIterationSettings
from .positioned_capture import PositionedCapture


class VideoFrameIterator(Iterator[BGRFrame]):
    """
    Per-iteration iterator that owns its own VideoCapture.

    Makes nested loops (e.g. for a in r: for b in r:) safe by not sharing cap state.
    """

    def __init__(self, reader: FrameIterationSettings) -> None:
        self.reader: FrameIterationSettings = reader
        cap = cv2.VideoCapture(reader.video_path)
        self._capture: PositionedCapture = PositionedCapture(cap)
        if not cap.isOpened():
            raise ValueError(
                f"Error: Failed to open the video file: {reader.video_path}"
            )
        self._cursor: FrameCursor = FrameCursor(self._capture, reader)
        self._last_yielded_frame_id: int | None = None

    @override
    def __next__(self) -> BGRFrame:
        item = self._cursor.read_next()
        if item is None:
            raise StopIteration
        self._last_yielded_frame_id, frame = item
        return frame

    def skip(self) -> None:
        """
        Advance past the next frame without decoding it.

        Raises
        ------
        StopIteration: If the current position is past the last frame.
        """
        if not self._cursor.skip():
            raise StopIteration

    @property
    def frame_id(self) -> int:
        """Last yielded frame id (e.g. for use by the owning VideoReader)."""
        if self._last_yielded_frame_id is not None:
            return self._last_yielded_frame_id
        return self.reader.iter_start_frame - 1

    @property
    def is_reach_end_of_video(self) -> bool:
        """Whether iteration has moved past the last frame."""
        return self._cursor.is_at_end

    def release(self) -> None:
        """Release the capture owned by this iterator. Safe to call twice."""
        if hasattr(self, "_capture"):
            self._capture.release()

    def __del__(self) -> None:
        self.release()
