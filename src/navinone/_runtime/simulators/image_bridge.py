# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Optional in-memory images using the same local socket protocol as MultiON."""
from __future__ import annotations

import io
import os
import socket
import tempfile
import time
from pathlib import Path

from navinone._runtime.communication.socket_channel import SocketChannel
from navinone._runtime.core.image import MemoryImage
from navinone._runtime.simulators.base_bridge import BaseBridge


class ImageBridge(BaseBridge):
    """Preserve encoded image bytes with either file or memory transport.

    Existing configurations save images. With ``save_images=false``, named
    observations and tool images travel as MemoryImage over private socket IPC;
    trajectory JSON contains only their names, just as in MultiON.
    """

    def __init__(self, workspace, simulator_kwargs=None):
        super().__init__(workspace, simulator_kwargs)
        if not isinstance(self.save_images, bool):
            raise ValueError("save_images must be a boolean")
        self._listener = self._connection = None

    @property
    def save_images(self):
        return self.simulator_kwargs.get("save_images", True)

    def run(self):
        if self.save_images:
            return super().run()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(str(self.workspace / "bridge.sock"))
            listener.listen(1)
            listener.settimeout(self.idle_timeout)
            self._listener = listener
            try:
                super().run()
            finally:
                if self._connection is not None:
                    self._connection.close()
                self._listener = self._connection = None
                self.close()

    def _receive_command(self):
        if self._listener is None:
            return super()._receive_command()
        if self._connection is None:
            sock, _ = self._listener.accept()
            self._connection = SocketChannel(sock)
        return self._connection.recv(deadline=time.monotonic() + self.idle_timeout)

    def _send_response(self, response):
        if self._connection is None:
            return super()._send_response(response)
        self._connection.send(response, deadline=time.monotonic() + self.idle_timeout)

    def _publish_image(self, image, path, image_format="PNG", **save_kwargs):
        path = Path(path)
        if not self.save_images:
            buffer = io.BytesIO()
            image.save(buffer, format=image_format, **save_kwargs)
            return MemoryImage(path.name, buffer.getvalue())
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                image.save(stream, format=image_format, **save_kwargs)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return str(path)

    def _save_image(self, image_array):
        from PIL import Image

        directory = Path(self.episode_output_dir) if self.episode_output_dir else self.workspace
        return self._publish_image(Image.fromarray(image_array),
                                   directory / f"step_{self.step_count:04d}.png")

    def _save_named_image(self, image_array, name):
        from PIL import Image, ImageEnhance

        cfg = self.simulator_kwargs
        image_format = cfg.get("observation_image_format", "PNG").upper()
        if image_format not in {"PNG", "JPEG"}:
            raise ValueError("observation_image_format must be PNG or JPEG")
        image = Image.fromarray(image_array)
        # Preserve legacy RGBA PNG unless a configuration explicitly requests
        # RGB, or chooses JPEG (which does not support an alpha channel).
        if image_format == "JPEG" or cfg.get("save_rgba") is False:
            image = image.convert("RGB")
        if cfg.get("enhance_images", False):
            image = ImageEnhance.Contrast(image).enhance(float(cfg.get("enhance_contrast", 1.0)))
            size = cfg.get("enhance_resize_to")
            if size:
                image = image.resize((int(size), int(size)))
        directory = Path(self.episode_output_dir) if self.episode_output_dir else self.workspace
        suffix = "jpg" if image_format == "JPEG" else "png"
        path = directory / f"step_{self.step_count:04d}_{name}.{suffix}"
        options = (dict(quality=95, subsampling=0, optimize=False, progressive=False)
                   if image_format == "JPEG" else {})
        return self._publish_image(image, path, image_format, **options)
