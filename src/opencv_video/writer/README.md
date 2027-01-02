# writer

## Overview

Encode a sequence of BGR images to a video file.

## Components

| Component | Description |
|------|------|
| [core.py](core.py) | `VideoWriter`: `write`, `release`, and context manager |
| [outlined_text.py](outlined_text.py) | `OutlinedText`: the outlined frame-index overlay |
| [parameter.py](parameter.py) | `VideoWriterParameters`: FPS, codec, and optional frame-index overlay |
