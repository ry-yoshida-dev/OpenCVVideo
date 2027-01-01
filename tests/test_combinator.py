from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from opencv_video import (
    BGRFrame,
    StopCriteria,
    VideoCombinator,
    VideoCombinatorParameters,
    VideoReader,
    VideoWriter,
    VideoWriterParameters,
    as_bgr_frame,
)

from .conftest import FRAME_HEIGHT, FRAME_WIDTH, VideoFactory, gray_level


def combine(
    paths: list[Path],
    output_path: Path,
    params: VideoCombinatorParameters,
) -> int:
    VideoCombinator(
        video_paths=[str(path) for path in paths],
        output_path=str(output_path),
        combinator_params=params,
        writer_params=VideoWriterParameters(fps=10),
    ).combine_videos()
    with VideoReader(str(output_path)) as reader:
        return len(reader)


@pytest.mark.parametrize(
    ("stop_criteria", "expected_frames"),
    [
        (StopCriteria.SHORT_VIDEO_END, 3),
        (StopCriteria.LONGEST_VIDEO_END, 5),
    ],
)
def test_stop_criteria(
    make_video: VideoFactory,
    tmp_path: Path,
    stop_criteria: StopCriteria,
    expected_frames: int,
) -> None:
    paths = [make_video("long.mp4", 5), make_video("short.mp4", 3)]
    params = VideoCombinatorParameters(
        rows=1,
        image_shape=(FRAME_HEIGHT, FRAME_WIDTH),
        stop_criteria=stop_criteria,
    )
    assert combine(paths, tmp_path / "grid.mp4", params) == expected_frames


def test_end_frame_limits_output(make_video: VideoFactory, tmp_path: Path) -> None:
    paths = [make_video("a.mp4", 5)]
    params = VideoCombinatorParameters(
        rows=1, image_shape=(FRAME_HEIGHT, FRAME_WIDTH), end_frame=2
    )
    assert combine(paths, tmp_path / "grid.mp4", params) == 2


def test_end_frame_zero_writes_no_video(
    make_video: VideoFactory, tmp_path: Path
) -> None:
    output_path = tmp_path / "grid.mp4"
    VideoCombinator(
        video_paths=[str(make_video("a.mp4", 3))],
        output_path=str(output_path),
        combinator_params=VideoCombinatorParameters(end_frame=0),
        writer_params=VideoWriterParameters(),
    ).combine_videos()
    assert not output_path.exists()


def test_grid_layout(make_video: VideoFactory, tmp_path: Path) -> None:
    paths = [make_video(f"{index}.mp4", 2) for index in range(3)]
    output_path = tmp_path / "grid.mp4"
    params = VideoCombinatorParameters(rows=2, image_shape=(FRAME_HEIGHT, FRAME_WIDTH))
    _ = combine(paths, output_path, params)
    with VideoReader(str(output_path)) as reader:
        # Three inputs in two rows need two columns.
        assert reader.extract_frame(0).shape == (FRAME_HEIGHT * 2, FRAME_WIDTH * 2, 3)


def test_letterbox_resize_keeps_aspect_ratio() -> None:
    image = np.full((10, 40, 3), 255, dtype=np.uint8)
    resized, ratio = VideoCombinator.letterbox_resize(image, (40, 40), color=(0, 0, 0))
    assert resized.shape == (40, 40, 3)
    assert ratio == 1.0
    # The 40x10 image is centered vertically with padding above and below.
    assert not resized[:15].any()
    assert resized[15:25].all()
    assert not resized[25:].any()


@pytest.mark.parametrize("shape", [(1, 1000, 3), (1000, 1, 3)])
def test_letterbox_keeps_one_pixel_of_an_extreme_ratio(
    shape: tuple[int, int, int],
) -> None:
    image = np.full(shape, 255, dtype=np.uint8)
    resized, _ = VideoCombinator.letterbox_resize(image, (10, 10), color=(0, 0, 0))
    assert resized.shape == (10, 10, 3)
    assert np.count_nonzero(resized[:, :, 0]) == 10


def test_empty_video_paths_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _ = VideoCombinator(
            video_paths=[],
            output_path=str(tmp_path / "grid.mp4"),
            combinator_params=VideoCombinatorParameters(),
            writer_params=VideoWriterParameters(),
        )


@pytest.mark.parametrize(
    "create",
    [
        lambda: VideoCombinatorParameters(rows=0),
        lambda: VideoCombinatorParameters(freq=0),
        lambda: VideoCombinatorParameters(iter_start_frame=-1),
        lambda: VideoCombinatorParameters(end_frame=-2),
        lambda: VideoCombinatorParameters(image_shape=(0, 10)),
    ],
)
def test_parameters_reject_invalid_values(
    create: Callable[[], VideoCombinatorParameters],
) -> None:
    with pytest.raises(ValueError):
        _ = create()


def mean_level(cell: BGRFrame) -> float:
    return float(np.mean(cell, dtype=np.float64))


def write_gray_video(path: Path, level: int, frame_count: int) -> Path:
    with VideoWriter(str(path), VideoWriterParameters(fps=10)) as writer:
        for _ in range(frame_count):
            writer.write(np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), level, dtype=np.uint8))
    return path


def test_inputs_fill_the_grid_row_by_row(tmp_path: Path) -> None:
    paths = [
        write_gray_video(tmp_path / f"{level}.mp4", level, 1)
        for level in (60, 120, 180)
    ]
    output_path = tmp_path / "grid.mp4"
    params = VideoCombinatorParameters(rows=2, image_shape=(FRAME_HEIGHT, FRAME_WIDTH))
    _ = combine(paths, output_path, params)
    with VideoReader(str(output_path)) as reader:
        frame = reader.extract_frame(0)
    upper, lower = frame[:FRAME_HEIGHT], frame[FRAME_HEIGHT:]
    cells = [
        upper[:, :FRAME_WIDTH],
        upper[:, FRAME_WIDTH:],
        lower[:, :FRAME_WIDTH],
        lower[:, FRAME_WIDTH:],
    ]
    levels = [mean_level(cell) for cell in cells]
    np.testing.assert_allclose(levels, [60, 120, 180, 0], atol=8)


def test_finished_input_turns_black(tmp_path: Path) -> None:
    paths = [
        write_gray_video(tmp_path / "short.mp4", 200, 1),
        write_gray_video(tmp_path / "long.mp4", 200, 3),
    ]
    output_path = tmp_path / "grid.mp4"
    params = VideoCombinatorParameters(
        rows=1,
        image_shape=(FRAME_HEIGHT, FRAME_WIDTH),
        stop_criteria=StopCriteria.LONGEST_VIDEO_END,
    )
    assert combine(paths, output_path, params) == 3
    with VideoReader(str(output_path)) as reader:
        frame = reader.extract_frame(2)
    assert mean_level(frame[:, :FRAME_WIDTH]) < 15
    assert mean_level(frame[:, FRAME_WIDTH:]) > 185


def test_start_frame_and_step_select_the_input_frames(
    make_video: VideoFactory, tmp_path: Path
) -> None:
    output_path = tmp_path / "grid.mp4"
    params = VideoCombinatorParameters(
        rows=1, image_shape=(FRAME_HEIGHT, FRAME_WIDTH), iter_start_frame=1, freq=3
    )
    assert combine([make_video("a.mp4", 9)], output_path, params) == 3
    with VideoReader(str(output_path)) as reader:
        levels = [mean_level(frame) for frame in reader]
    np.testing.assert_allclose(
        levels, [gray_level(1), gray_level(4), gray_level(7)], atol=8
    )


def test_letterbox_scales_down_a_tall_image_with_gray_sides() -> None:
    image = np.full((80, 20, 3), 255, dtype=np.uint8)
    resized, ratio = VideoCombinator.letterbox_resize(image, (40, 50))
    assert ratio == 0.5
    assert resized.shape == (40, 50, 3)
    np.testing.assert_array_equal(resized[:, 20:30], 255)
    np.testing.assert_array_equal(resized[:, :20], 114)
    np.testing.assert_array_equal(resized[:, 30:], 114)


def test_letterbox_returns_an_image_of_the_target_shape_unchanged() -> None:
    image = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    resized, ratio = VideoCombinator.letterbox_resize(as_bgr_frame(image), (4, 5))
    assert ratio == 1.0
    np.testing.assert_array_equal(resized, image)
