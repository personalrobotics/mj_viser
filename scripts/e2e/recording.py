# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Siddhartha Srinivasa

"""Recording caller-supplied states, without ssrobot.

A StateRecorder of the fixture model: the model is hidden until the first state, states
A and B show at their times, the text changes with them, and time cannot go back. The
recording itself is decoded: each state's frame poses are MuJoCo's kinematics of it.
The playback command serves the recording, unchanged, with Viser's built client, and
refuses a file that is not a recording. The ssrobot integration's replay command, run
without ssrobot, says what it needs and writes nothing.
"""

from __future__ import annotations

import signal
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urljoin, urlsplit

import mujoco

from e2e.fixtures import STATES, expect_raises, kinematics
from e2e.oracles import check_world_poses, recorded_local_poses, replay_recording
from mj_viser import MujocoViewer, StateRecorder
from mj_viser.recording import TEXT


def check_recording(model: mujoco.MjModel) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with StateRecorder(model) as recorder:
        recorder.advance(1_000_000_000)  # the recording starts here
        recorder.text(["nothing yet"])
        recorder.advance(1_100_000_000)
        recorder.show(kinematics(model, STATES["A"]))
        recorder.text(["state A"])
        recorder.advance(1_300_000_000)
        recorder.show(kinematics(model, STATES["B"]))
        recorder.text(["state B"])
        out["time_goes_back"] = expect_raises(ValueError, lambda: recorder.advance(1_200_000_000))
        recording = recorder.finish()
    messages = replay_recording(recording)
    root_hidden = [
        (round(t, 6), m["visible"])
        for t, m in messages
        if m["type"] == "SetSceneNodeVisibilityMessage" and m.get("name", "").endswith("/b0_world")
    ]
    if root_hidden[:1] != [(0.0, False)] or (0.1, True) not in root_hidden:
        raise SystemExit(f"the model's visibility over the recording: {root_hidden}")
    scene = MujocoViewer(model).scene_report()
    for name, before in (("A", 0.2), ("B", float("inf"))):
        check_world_poses(recorded_local_poses(messages, before), scene, model, kinematics(model, STATES[name]), name)
    texts = [
        (round(t, 6), (m.get("props") or m.get("updates") or {}).get("text"))
        for t, m in messages
        if m.get("name") == TEXT
    ]
    texts = [(t, s) for t, s in texts if s]
    if texts != [(0.0, "nothing yet"), (0.1, "state A"), (0.3, "state B")]:
        raise SystemExit(f"recorded text {texts}")
    out["states"] = ["A at 0.1 s", "B at 0.3 s"]
    out["playback"] = check_playback(recording)

    # The ssrobot replay command without ssrobot: a clear failure, and no output.
    with tempfile.TemporaryDirectory() as root:
        dest = Path(root) / "replay"
        result = subprocess.run(
            [sys.executable, "-I", "-m", "mj_viser.integrations.ssrobot.replay", str(Path(root) / "bundle"), str(dest)],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0 or "needs ssrobot" not in result.stderr or any(Path(root).iterdir()):
            raise SystemExit(f"the replay command without ssrobot: {result}")
    out["replay_command_without_ssrobot"] = result.stderr.strip().splitlines()[-1]
    return out


def check_playback(recording: bytes) -> dict[str, Any]:
    """``python -m mj_viser.playback``, as a user runs it: the URL it prints opens Viser's
    built client in playback mode on the recording, served byte for byte and left in place.
    Ctrl+C stops it. A file that is not a recording is refused before anything is served."""
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "run.viser"
        path.write_bytes(recording)
        url = serve_playback([sys.executable, "-I", "-m", "mj_viser.playback", str(path)], recording)
        if path.read_bytes() != recording or sorted(p.name for p in Path(root).iterdir()) != ["run.viser"]:
            raise SystemExit("playback changed the recording or wrote beside it")

        not_recording = Path(root) / "conversion.json"
        not_recording.write_text("{}\n")
        refused = subprocess.run(
            [sys.executable, "-I", "-m", "mj_viser.playback", str(not_recording)], capture_output=True, text=True
        )
        if refused.returncode != 2 or "not a Viser recording" not in refused.stderr or refused.stdout:
            raise SystemExit(f"the playback command on a non-recording: {refused}")
    return {"url": url, "refused": refused.stderr.strip().replace(str(not_recording), "FILE")}


def serve_playback(command: list[str], recording: bytes) -> str:
    """Run a playback ``command`` on a free port; check that the URL it prints serves
    Viser's built client, and the recording at the client's ``playbackPath``, and nothing
    else; stop it with Ctrl+C. Returns the URL, with its host and port replaced."""
    client = files("viser").joinpath("client", "build", "index.html").read_bytes()
    server = subprocess.Popen([*command, "--port", "0"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert server.stdout is not None and server.stderr is not None
        printed = [server.stdout.readline() for _ in range(3)]
        url = next((line.split()[1] for line in printed if line.startswith("Open ")), None)
        if url is None:
            raise SystemExit(f"the playback command printed no URL: {printed} {server.stderr.read()}")
        with urllib.request.urlopen(url, timeout=10) as page:
            if page.read() != client or not page.headers["Content-Type"].startswith("text/html"):
                raise SystemExit(f"{url} is not Viser's built client")
        playback_path = parse_qs(urlsplit(url).query).get("playbackPath", [""])[0]
        with urllib.request.urlopen(urljoin(url, playback_path), timeout=10) as served:
            if served.read() != recording:
                raise SystemExit(f"{playback_path} is not the recording")
        try:
            urllib.request.urlopen(urljoin(url, "/run.viser"), timeout=10)
            raise SystemExit("the playback server serves files other than the client and recording")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
        server.send_signal(signal.SIGINT)
        if server.wait(timeout=10) != 0:
            raise SystemExit(f"the playback command exited {server.returncode} on Ctrl+C: {server.stderr.read()}")
    finally:
        server.kill()
        server.wait()
    return url.replace(urlsplit(url).netloc, "HOST")
