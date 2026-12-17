# Adapted for NavInOne from the Apache-2.0 EASI runtime.
"""Private same-node IPC with a deadline covering each complete exchange."""
from __future__ import annotations

import pickle
import socket
import struct
import time


class SocketChannel:
    """Length-prefixed objects over a trusted, private Unix socket.

    Protocol 4 also works in the older Python environments used by simulators.
    A shared monotonic deadline bounds the send, header and complete payload.
    """

    def __init__(self, sock: socket.socket):
        self._socket = sock

    @classmethod
    def connect(cls, path, timeout: float):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(timeout)
            sock.connect(str(path))
        except BaseException:
            sock.close()
            raise
        return cls(sock)

    def _set_deadline(self, deadline: float) -> None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Socket exchange deadline exceeded")
        self._socket.settimeout(remaining)

    def send(self, value, *, deadline: float) -> None:
        payload = pickle.dumps(value, protocol=4)
        self._set_deadline(deadline)
        self._socket.sendall(struct.pack("!Q", len(payload)))
        self._set_deadline(deadline)
        self._socket.sendall(payload)

    def _receive_bytes(self, size: int, deadline: float) -> bytes:
        chunks = []
        while size:
            self._set_deadline(deadline)
            chunk = self._socket.recv(min(size, 1024 * 1024))
            if not chunk:
                raise EOFError("Bridge socket closed during response")
            chunks.append(chunk)
            size -= len(chunk)
        return b"".join(chunks)

    def recv(self, *, deadline: float):
        size, = struct.unpack("!Q", self._receive_bytes(8, deadline))
        return pickle.loads(self._receive_bytes(size, deadline))

    def close(self) -> None:
        self._socket.close()
