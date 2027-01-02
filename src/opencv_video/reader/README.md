# reader

## Overview

Video frame reading with seek/read strategy selection, safe nested iteration, and optional background prefetch.

## Components

| Component | Description |
|------|------|
| [video_reader.py](video_reader.py) | `VideoReader`: iteration, frame extraction, and optional prefetch |
| [frame_iterator.py](frame_iterator.py) | `VideoFrameIterator`: per-iteration capture for safe nested loops |
| [iteration_settings.py](iteration_settings.py) | `FrameIterationSettings`: reader settings a frame iterator depends on |
| [frame_cursor.py](frame_cursor.py) | `FrameCursor`: stepping through a video and deciding where it ends, for every way of iterating |
| [positioned_capture.py](positioned_capture.py) | `PositionedCapture`: reading a frame by seeking or reading on, knowing the position of the capture |
| [buffer.py](buffer.py) | `FrameBuffer`: background thread and bounded queue for `use_queue=True` |
| [utils.py](utils.py) | Shared constants |
