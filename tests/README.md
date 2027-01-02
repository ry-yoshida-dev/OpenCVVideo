# tests

## Overview

Pytest suite for `opencv_video`. Videos are generated per test in a temporary directory.

## Components

| Component | Description |
|------|------|
| [conftest.py](conftest.py) | `make_video` fixture that writes a small video with a distinct gray level per frame |
| [test_types.py](test_types.py) | `as_bgr_frame` validation and `VideoExtension` |
| [test_buffer.py](test_buffer.py) | `FrameBuffer` stopping, restarting, and waking its consumer |
| [test_reader.py](test_reader.py) | `VideoReader` iteration, prefetch, nested loops, frame extraction, `skip`, and where the video ends |
| [test_writer.py](test_writer.py) | `VideoCodec`, `VideoWriterParameters`, and `VideoWriter` |
| [test_combinator.py](test_combinator.py) | `VideoCombinator` stop criteria, grid layout, letterboxing, and parameter validation |
