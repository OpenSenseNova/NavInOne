# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Image references with optional encoded bytes, without changing prompt inputs."""
from __future__ import annotations

import io


class MemoryImage(str):
    """A log-friendly filename carrying image bytes over local socket IPC.

    JSON logs contain only the filename; pickle retains the payload. Keeping
    the original PNG/JPEG bytes preserves exact model inputs and permits
    resampling any earlier frame without retaining decoded RGB arrays.
    """

    def __new__(cls, name: str, data: bytes):
        value = super().__new__(cls, name)
        value.data = data
        return value

    def __getnewargs__(self):
        return str(self), self.data


def open_image(reference):
    from PIL import Image
    return Image.open(io.BytesIO(reference.data) if isinstance(reference, MemoryImage) else reference)


def release_image_payloads(observation):
    """Drop bytes after episode scoring, before retaining aggregate trajectories."""
    if isinstance(observation.rgb_path, MemoryImage):
        observation.rgb_path = str(observation.rgb_path)
        observation.metadata = {k: str(v) if isinstance(v, MemoryImage) else v
                                for k, v in observation.metadata.items()}
