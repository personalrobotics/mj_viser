# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Siddhartha Srinivasa

"""Serve a finished ``.viser`` recording for playback in a browser.

Viser's wheel ships its client already built. :func:`serve_recording` serves that client
and one recording from a local HTTP server, and :attr:`PlaybackServer.url` opens the
client's player on the recording, with its play, pause, and timeline controls. Nothing
is built, rendered, or simulated: the recording is served as it is on disk.

``python -m mj_viser.playback RECORDING`` does the same from a shell: it prints the URL
and serves until interrupted.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlsplit

__all__ = ["PlaybackServer", "serve_recording"]

_RECORDING_PATH = "/recording.viser"
# A .viser file is the uncompressed size (8 bytes, little-endian), then one zstd frame.
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


class PlaybackServer(ThreadingHTTPServer):
    """A local HTTP server for one recording and Viser's built client.

    It serves the client at ``/`` and the recording at ``/recording.viser``, read from
    disk at each request, and nothing else. Run it with ``serve_forever()``; close it
    with ``shutdown()`` from another thread and ``server_close()``, or use it as a
    context manager.
    """

    def __init__(self, recording: Path, client: bytes, host: str, port: int) -> None:
        self.recording = recording
        """The recording served."""
        self._client = client
        super().__init__((host, port), _Handler)

    @property
    def url(self) -> str:
        """The address that opens the player on the recording."""
        host, port = str(self.server_address[0]), self.server_address[1]
        if host in ("", "0.0.0.0", "::"):
            host = "localhost"
        elif ":" in host:
            host = f"[{host}]"
        return f"http://{host}:{port}/?playbackPath={_RECORDING_PATH}"


class _Handler(BaseHTTPRequestHandler):
    server: PlaybackServer

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self._send(self.server._client, "text/html; charset=utf-8")
        elif path == _RECORDING_PATH:
            try:
                body = self.server.recording.read_bytes()
            except OSError as e:
                self.send_error(HTTPStatus.NOT_FOUND, f"the recording cannot be read: {e}")
                return
            self._send(body, "application/octet-stream")
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def _send(self, body: bytes, content_type: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass  # one line per request would bury the URL


def serve_recording(recording: str | os.PathLike[str], *, host: str = "localhost", port: int = 8000) -> PlaybackServer:
    """A server, bound and ready to ``serve_forever()``, that plays ``recording``.

    Args:
        recording: A ``.viser`` file, such as :meth:`StateRecorder.finish` writes. It is
            served in place, never copied or changed.
        host: The interface to listen on. The default serves this machine only.
        port: The port; 0 picks a free one. :attr:`PlaybackServer.url` has the one used.

    Raises:
        ValueError: If ``recording`` is not a file or not a Viser recording.
        FileNotFoundError: If the installed Viser has no built client.
        OSError: If the port cannot be bound.
    """
    path = Path(recording).resolve()
    if not path.is_file():
        raise ValueError(f"{recording} is not a file")
    with path.open("rb") as f:
        head = f.read(12)
    if head[8:12] != _ZSTD_MAGIC:
        raise ValueError(f"{recording} is not a Viser recording")
    client = files("viser").joinpath("client", "build", "index.html")
    if not client.is_file():
        raise FileNotFoundError(f"the installed viser has no built client ({client})")
    return PlaybackServer(path, client.read_bytes(), host, port)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mj_viser.playback",
        description="Serve a .viser recording for playback in a browser, until interrupted.",
    )
    parser.add_argument("recording", help="the .viser file")
    parser.add_argument("--host", default="localhost", help="interface to listen on (default: localhost)")
    parser.add_argument("--port", type=int, default=8000, help="port; 0 picks a free one (default: 8000)")
    args = parser.parse_args(argv)
    try:
        server = serve_recording(args.recording, host=args.host, port=args.port)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    with server:
        print(f"Playing {server.recording}", flush=True)
        print(f"Open {server.url}", flush=True)
        print("Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
