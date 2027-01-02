from ..types import BGRFrame
from .iteration_settings import FrameIterationSettings
from .positioned_capture import PositionedCapture


class FrameCursor:
    """
    Walks through a video in steps of `freq`, and decides where the video ends.

    The frame count of the metadata is wrong for some files and not positive for live
    streams, so a failed read always ends the walk. The count only spares reads that need
    a seek, since OpenCV seeks past the last frame to the last frame.
    """

    def __init__(
        self, capture: PositionedCapture, settings: FrameIterationSettings
    ) -> None:
        """
        Start at `iter_start_frame`.

        Parameters
        ----------
        capture : PositionedCapture
            The capture to read from, which may be shared.
        settings : FrameIterationSettings
            Start, step and frame count of the walk.
        """
        self._capture: PositionedCapture = capture
        self._settings: FrameIterationSettings = settings
        self._next_frame_id: int = settings.iter_start_frame
        self._is_ended: bool = False

    @property
    def is_at_end(self) -> bool:
        """Whether a read failed or the next frame lies past the frame count."""
        return self._is_ended or 0 < self._settings.total_frame <= self._next_frame_id

    def read_current(self) -> BGRFrame | None:
        """
        Read the next frame without advancing.

        Returns
        -------
        BGRFrame | None
            The frame, or None at the end of the video.
        """
        freq = self._settings.freq
        # A step that does not advance would repeat one frame forever.
        if self._is_ended or freq < 1:
            return None
        max_read_distance = freq - 1 if freq <= self._settings.freq_th else 0
        if self.is_at_end and not self._capture.is_within_reach(
            self._next_frame_id, max_read_distance
        ):
            return None
        return self._capture.read_at(self._next_frame_id, max_read_distance)

    def read_next(self) -> tuple[int, BGRFrame] | None:
        """
        Read the next frame and advance by one step.

        Returns
        -------
        tuple[int, BGRFrame] | None
            The frame id and the frame, or None at the end of the video, from then on.
        """
        frame = self.read_current()
        if frame is None:
            self._is_ended = True
            return None
        frame_id = self._next_frame_id
        self._next_frame_id += self._settings.freq
        return frame_id, frame

    def skip(self) -> bool:
        """
        Advance by one step, without decoding when the frame count covers the frame.

        Returns
        -------
        bool
            Whether there was a frame to skip.
        """
        is_counted = self._next_frame_id < self._settings.total_frame
        if is_counted and not self._is_ended:
            self._next_frame_id += self._settings.freq
            return True
        return self.read_next() is not None
