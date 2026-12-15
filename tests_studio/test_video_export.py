"""T-F13-EXPORT-QA: synthetic storyboard, actual MP4 and rejected codec failures."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from nexus_studio.config import StudioConfig
from nexus_studio.engines import AssetStore, ImageStudioEngine, VideoStudioEngine


def _storyboard(folder: str, audio_s: float = 0.0):
    cfg = StudioConfig(data_dir=folder, workspace_dir=folder, port=0)
    assets = AssetStore(cfg.assets_dir)
    keyframes = []
    for color in ("navy", "gold"):
        path = assets.new_path("image", "png")
        Image.new("RGB", (256, 256), color).save(path)
        keyframes.append(assets.register("image", path, color)["id"])
    body = {
        "generation_mode": "storyboard_preview",
        "format": "mp4",
        "keyframe_ids": keyframes,
        "width": 256,
        "height": 256,
        "fps": 12,
        "duration_s": 1.0,
    }
    if audio_s:
        wav = assets.new_path("audio", "wav")
        with wave.open(str(wav), "wb") as stream:
            stream.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            stream.writeframes(
                b"".join(
                    struct.pack("<h", round(10000 * math.sin(2 * math.pi * 440 * i / 24000)))
                    for i in range(round(24000 * audio_s))
                )
            )
        body["audio_asset_id"] = assets.register("audio", wav, "440 Hz")["id"]
    return VideoStudioEngine(cfg, assets, ImageStudioEngine(cfg, assets)), body


class ExportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.engine, self.body = _storyboard(folder.name, 1.0)
        self.video_dir = self.engine.cfg.assets_dir / "videos"

    def assert_no_video(self):
        self.assertEqual(list(self.video_dir.iterdir()), [])
        records = json.loads(self.engine.assets.index_path.read_text(encoding="utf-8"))
        self.assertFalse(any(row["kind"] == "video" for row in records))

    def test_v01_missing_ffmpeg_is_not_a_successful_webp(self):
        with patch("shutil.which", return_value=None), self.assertRaisesRegex(RuntimeError, "ffmpeg"):
            self.engine.generate(self.body)
        self.assert_no_video()

    def test_v02_failed_or_incomplete_encoder_is_never_registered(self):
        for rc, data in [(1, b"partial"), (0, None), (0, b""), (0, b"not a movie")]:

            def fake(command, *args, data=data, rc=rc, **kwargs):
                if data is not None:
                    Path(command[-1]).write_bytes(data)
                return subprocess.CompletedProcess(command, rc, stdout=b"", stderr=b"")

            with (
                self.subTest(rc=rc, data=data),
                patch("shutil.which", return_value="ffmpeg"),
                patch("subprocess.run", side_effect=fake),
                self.assertRaises(RuntimeError),
            ):
                self.engine.generate(self.body)
            self.assert_no_video()

    def test_v03_no_files_after_encoder_exception(self):
        with (
            patch("shutil.which", return_value="ffmpeg"),
            patch("subprocess.run", side_effect=OSError("could not launch")),
            self.assertRaises((OSError, RuntimeError)),
        ):
            self.engine.generate(self.body)
        self.assert_no_video()

    def test_v04_no_silent_audio_loss(self):
        with patch("shutil.which", return_value="ffmpeg"), self.assertRaisesRegex(ValueError, "audio"):
            self.engine.generate({**self.body, "audio_asset_id": "missing"})
        self.assert_no_video()
