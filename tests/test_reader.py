from pathlib import Path

import numpy as np
import pytest

from opencv_video import BGRFrame, VideoReader

from .conftest import FRAME_HEIGHT, FRAME_WIDTH, VideoFactory, gray_level

# Tolerance for the mean gray level of a frame after lossy encoding.
GRAY_TOLERANCE = 6


def assert_frame_id(frame: BGRFrame, frame_id: int) -> None:
    assert (
        abs(float(np.mean(frame, dtype=np.float64)) - gray_level(frame_id))
        <= GRAY_TOLERANCE
    )


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _ = VideoReader(str(tmp_path / "missing.mp4"))


def test_len_and_full_iteration(make_video: VideoFactory) -> None:
    path = make_video("video.mp4", 10)
    with VideoReader(str(path)) as reader:
        assert len(reader) == 10
        frames = list(reader)
    assert len(frames) == 10
    assert frames[0].shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    for frame_id, frame in enumerate(frames):
        assert_frame_id(frame, frame_id)


@pytest.mark.parametrize(
    ("iter_start_frame", "freq", "expected_ids"),
    [
        (0, 2, [0, 2, 4, 6, 8]),
        (5, 1, [5, 6, 7, 8, 9]),
        (1, 3, [1, 4, 7]),
        # Above freq_th, the reader seeks instead of reading sequentially.
        (0, 11, [0]),
    ],
)
def test_iteration_respects_start_and_freq(
    make_video: VideoFactory,
    iter_start_frame: int,
    freq: int,
    expected_ids: list[int],
) -> None:
    path = make_video("video.mp4", 10)
    with VideoReader(str(path), iter_start_frame=iter_start_frame, freq=freq) as reader:
        frames = list(reader)
    assert len(frames) == len(expected_ids)
    for frame_id, frame in zip(expected_ids, frames, strict=True):
        assert_frame_id(frame, frame_id)


def test_iteration_with_queue(make_video: VideoFactory) -> None:
    path = make_video("video.mp4", 10)
    with VideoReader(str(path), freq=2, use_queue=True) as reader:
        frames = list(reader)
        assert reader.frame_id == 8
    assert len(frames) == 5
    for frame_id, frame in zip([0, 2, 4, 6, 8], frames, strict=True):
        assert_frame_id(frame, frame_id)


def test_nested_iteration_is_independent(make_video: VideoFactory) -> None:
    path = make_video("video.mp4", 3)
    with VideoReader(str(path)) as reader:
        outer_count = 0
        for _ in reader:
            outer_count += 1
            assert len(list(reader)) == 3
    # The inner loop replaces the reader's current iterator, but the outer loop keeps its own.
    assert outer_count == 3


def test_extract_frame_by_seek_and_by_read(make_video: VideoFactory) -> None:
    path = make_video("video.mp4", 10)
    with VideoReader(str(path)) as reader:
        assert_frame_id(reader.extract_frame(7), 7)
        # Backwards forces a seek.
        assert_frame_id(reader.extract_frame(2), 2)
        # A short step forwards is served by sequential reads.
        assert_frame_id(reader.extract_frame(4), 4)


def test_extract_frame_out_of_range_raises(make_video: VideoFactory) -> None:
    path = make_video("video.mp4", 3)
    with VideoReader(str(path)) as reader, pytest.raises(ValueError):
        _ = reader.extract_frame(50)


def test_skip_advances_without_returning_frame(make_video: VideoFactory) -> None:
    path = make_video("video.mp4", 5)
    with VideoReader(str(path)) as reader:
        iterator = iter(reader)
        assert_frame_id(next(iterator), 0)
        reader.skip()
        assert_frame_id(next(iterator), 2)
        assert reader.frame_id == 2


def test_file_that_is_no_video_raises(tmp_path: Path) -> None:
    path = tmp_path / "text.mp4"
    _ = path.write_text("not a video")
    with pytest.raises(ValueError, match="Failed to open"):
        _ = VideoReader(str(path))


def test_next_without_iter_reads_from_the_start(make_video: VideoFactory) -> None:
    path = make_video("video.mp4", 6)
    with VideoReader(str(path), iter_start_frame=1, freq=2) as reader:
        for frame_id in (1, 3, 5):
            assert_frame_id(next(reader), frame_id)
            assert reader.frame_id == frame_id
        with pytest.raises(StopIteration):
            _ = next(reader)


def test_skip_without_iter_moves_by_one_step(make_video: VideoFactory) -> None:
    path = make_video("video.mp4", 8)
    with VideoReader(str(path), freq=2) as reader:
        reader.skip()
        assert_frame_id(next(reader), 2)
        reader.skip()
        assert_frame_id(next(reader), 6)


def test_next_on_the_reader_moves_the_running_iteration(
    make_video: VideoFactory,
) -> None:
    path = make_video("video.mp4", 4)
    with VideoReader(str(path)) as reader:
        iterator = iter(reader)
        assert reader.frame_id == -1
        assert_frame_id(next(iterator), 0)
        assert_frame_id(next(reader), 1)
        assert_frame_id(next(iterator), 2)
        assert reader.frame_id == 2


def test_iteration_stops_after_release(make_video: VideoFactory) -> None:
    reader = VideoReader(str(make_video("video.mp4", 4)))
    iterator = iter(reader)
    _ = next(iterator)
    reader.release()
    with pytest.raises(StopIteration):
        _ = next(iterator)


def test_queue_iteration_restarts_from_the_first_frame(
    make_video: VideoFactory,
) -> None:
    path = make_video("video.mp4", 6)
    with VideoReader(
        str(path), iter_start_frame=1, use_queue=True, queue_size=1
    ) as reader:
        for _ in range(2):
            frames = list(reader)
            assert len(frames) == 5
            for frame_id, frame in zip(range(1, 6), frames, strict=True):
                assert_frame_id(frame, frame_id)


def test_queue_skip_drops_one_frame(make_video: VideoFactory) -> None:
    path = make_video("video.mp4", 5)
    with VideoReader(str(path), use_queue=True) as reader:
        iterator = iter(reader)
        reader.skip()
        assert_frame_id(next(iterator), 1)
        assert reader.frame_id == 1
        assert len(list(iterator)) == 5


def test_extract_frame_during_queue_iteration_keeps_the_position(
    make_video: VideoFactory,
) -> None:
    path = make_video("video.mp4", 10)
    with VideoReader(str(path), use_queue=True, queue_size=1) as reader:
        iterator = iter(reader)
        assert_frame_id(next(iterator), 0)
        assert_frame_id(reader.extract_frame(7), 7)
        with pytest.raises(ValueError, match="frame 50"):
            _ = reader.extract_frame(50)
        for frame_id in range(1, 10):
            assert_frame_id(next(iterator), frame_id)


def test_extract_frame_far_forward_and_twice(make_video: VideoFactory) -> None:
    path = make_video("video.mp4", 30)
    with VideoReader(str(path)) as reader:
        # Near targets are read, far ones are sought, and both must land exactly.
        for frame_id in (0, 29, 3, 23, 24, 24, 2, 23):
            assert_frame_id(reader.extract_frame(frame_id), frame_id)


def test_extract_frame_read_past_the_end_raises(make_video: VideoFactory) -> None:
    path = make_video("video.mp4", 5)
    with VideoReader(str(path)) as reader:
        assert_frame_id(reader.extract_frame(3), 3)
        with pytest.raises(ValueError, match="frame 8"):
            _ = reader.extract_frame(8)


@pytest.mark.parametrize("is_iterating", [False, True])
def test_skip_stops_after_the_last_frame(
    make_video: VideoFactory, is_iterating: bool
) -> None:
    with VideoReader(str(make_video("short.mp4", 3))) as reader:
        if is_iterating:
            _ = iter(reader)
        for _ in range(3):
            assert not reader.is_reach_end_of_video
            reader.skip()
        assert reader.is_reach_end_of_video
        for _ in range(2):
            with pytest.raises(StopIteration):
                reader.skip()


@pytest.mark.parametrize("is_iterating", [False, True])
def test_end_is_reached_with_the_last_frame(
    make_video: VideoFactory, is_iterating: bool
) -> None:
    with VideoReader(str(make_video("short.mp4", 3))) as reader:
        if is_iterating:
            _ = iter(reader)
        for is_last in (False, False, True):
            _ = next(reader)
            assert reader.is_reach_end_of_video == is_last


def test_queue_reaches_the_end_with_the_last_frame(make_video: VideoFactory) -> None:
    path = make_video("video.mp4", 3)
    with VideoReader(str(path), use_queue=True) as reader:
        flags = [reader.is_reach_end_of_video for _ in reader]
        assert flags == [False, False, True]
        assert reader.is_reach_end_of_video


def test_extract_frame_does_not_disturb_next(make_video: VideoFactory) -> None:
    path = make_video("video.mp4", 12)
    with VideoReader(str(path)) as reader:
        assert_frame_id(next(reader), 0)
        assert_frame_id(reader.extract_frame(5), 5)
        assert_frame_id(next(reader), 1)
        assert_frame_id(next(reader), 2)
        # Reading moved the capture since the last extraction.
        assert_frame_id(reader.extract_frame(7), 7)
        assert_frame_id(reader.extract_frame(3), 3)
        assert_frame_id(next(reader), 3)


@pytest.mark.parametrize("use_queue", [False, True])
@pytest.mark.parametrize("claimed_count", [0, -1, 3, 9])
def test_iteration_reads_every_frame_despite_a_wrong_frame_count(
    make_video: VideoFactory, claimed_count: int, use_queue: bool
) -> None:
    path = make_video("video.mp4", 6)
    with VideoReader(str(path), use_queue=use_queue) as reader:
        reader.total_frame = claimed_count
        assert sum(1 for _ in reader) == 6
        assert reader.is_reach_end_of_video


def test_skip_ends_without_a_frame_count(make_video: VideoFactory) -> None:
    with VideoReader(str(make_video("video.mp4", 4))) as reader:
        reader.total_frame = 0
        for _ in range(4):
            reader.skip()
        with pytest.raises(StopIteration):
            reader.skip()


@pytest.mark.parametrize("use_queue", [False, True])
def test_next_keeps_raising_after_the_end(
    make_video: VideoFactory, use_queue: bool
) -> None:
    path = make_video("video.mp4", 2)
    with VideoReader(str(path), use_queue=use_queue) as reader:
        assert len(list(reader)) == 2
        for _ in range(3):
            with pytest.raises(StopIteration):
                _ = next(reader)


def test_negative_frame_cannot_be_extracted(make_video: VideoFactory) -> None:
    path = make_video("video.mp4", 3)
    with VideoReader(str(path)) as reader, pytest.raises(ValueError, match="frame -1"):
        _ = reader.extract_frame(-1)
