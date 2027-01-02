import cv2
import numpy as np

from ..types import BGRFrame


class OutlinedText:
    """
    White text with a black outline, readable on bright and dark frames.

    The outline is grown from the drawn text itself. A thicker black text below it, the
    usual way, does not show in OpenCV 5, which draws both about equally thick.
    """

    ORIGIN: tuple[int, int] = (30, 40)
    FONT_SCALE: float = 0.6
    THICKNESS: int = 2
    # Rows from the top of the frame the text can reach, so that only they are processed.
    STRIP_HEIGHT: int = 60

    @classmethod
    def draw(cls, frame: BGRFrame, text: str) -> None:
        """
        Draw a text near the top left corner.

        Parameters
        ----------
        frame : BGRFrame
            The frame to draw on in place.
        text : str
            The text.
        """
        strip = frame[: cls.STRIP_HEIGHT]
        mask = np.zeros(strip.shape[:2], dtype=np.uint8)
        _ = cv2.putText(
            mask,
            text,
            cls.ORIGIN,
            cv2.FONT_HERSHEY_SIMPLEX,
            cls.FONT_SCALE,
            255,
            cls.THICKNESS,
        )
        strip[cv2.dilate(mask, np.ones((3, 3), dtype=np.uint8)) > 0] = 0
        strip[mask > 0] = 255
