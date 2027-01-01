import cv2

from ..types import BGRFrame, as_bgr_frame


class PositionedCapture:
    """
    A capture that knows which frame it gives next.

    Every read goes through `read_at`, so callers sharing one capture never mistake
    where another one left it. Moving the underlying capture directly breaks this.
    """

    def __init__(self, capture: cv2.VideoCapture) -> None:
        """
        Track the position of a capture.

        Parameters
        ----------
        capture : cv2.VideoCapture
            The opened capture to read from.
        """
        self._capture: cv2.VideoCapture = capture
        # None while unknown, which makes the next read seek.
        self._position: int | None = None

    def is_within_reach(self, frame_id: int, max_read_distance: int) -> bool:
        """
        Whether a frame is reached by reading on, without a seek.

        Parameters
        ----------
        frame_id : int
            Zero-based frame index.
        max_read_distance : int
            Largest number of frames to read past on the way.

        Returns
        -------
        bool
            False also when the position is unknown.
        """
        return (
            self._position is not None
            and 0 <= frame_id - self._position <= max_read_distance
        )

    def read_at(self, frame_id: int, max_read_distance: int = 0) -> BGRFrame | None:
        """
        Read one frame, seeking unless it is within reach.

        Parameters
        ----------
        frame_id : int
            Zero-based frame index.
        max_read_distance : int
            Largest number of frames to read past instead of seeking.

        Returns
        -------
        BGRFrame | None
            The frame, or None when the video has no such frame.
        """
        if frame_id < 0:
            return None
        position = self._position
        if position is None or not self.is_within_reach(frame_id, max_read_distance):
            _ = self._capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            position = frame_id
        # Stays unknown when a read fails on the way.
        self._position = None
        for _ in range(frame_id - position):
            if not self._capture.grab():
                return None
        is_read, frame = self._capture.read()
        if not is_read:
            return None
        self._position = frame_id + 1
        return as_bgr_frame(frame)

    def release(self) -> None:
        """Release the capture. Reads fail afterwards."""
        self._capture.release()
        self._position = None
