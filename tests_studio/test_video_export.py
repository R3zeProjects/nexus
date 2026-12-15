"""T-F13-EXPORT-QA: synthetic storyboard, actual MP4 and rejected codec failures."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from fractions import Fraction
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from nexus_studio.config import StudioConfig
from nexus_studio.engines import AssetStore, ImageStudioEngine, VideoStudioEngine
from nexus_studio.server import create_server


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


def _probe(clip: Path) -> dict:
    entries = "stream=codec_type,codec_name,width,height,avg_frame_rate,duration,nb_read_frames"
    report = subprocess.check_output(
        ["ffprobe", "-v", "error", "-count_frames", "-show_entries", entries, "-of", "json", str(clip)],
        timeout=30,
    )
    streams = {s["codec_type"]: s for s in json.loads(report)["streams"]}
    video = streams["video"]
    audio = streams.get("audio")
    frames = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(clip),
            "-map",
            "0:v:0",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        timeout=30,
    )
    observed = {
        "frames": int(video["nb_read_frames"]),
        "fps": float(Fraction(video["avg_frame_rate"])),
        "duration_s": float(video["duration"]),
        "video": video["codec_name"],
        "width": video["width"],
        "height": video["height"],
        "frame_sha256": hashlib.sha256(frames).hexdigest(),
        "audio": None,
        "audio_s": 0.0,
        "peak": 0,
        "tail_peak": 0,
    }
    if audio:
        pcm = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-i",
                str(clip),
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                "24000",
                "-f",
                "s16le",
                "pipe:1",
            ],
            timeout=30,
        )
        levels = [abs(sample[0]) for sample in struct.iter_unpack("<h", pcm)]
        observed.update(
            audio=audio["codec_name"],
            audio_s=float(audio["duration"]),
            peak=max(levels, default=0),
            tail_peak=max(levels[-2400:], default=0),
        )
    return observed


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

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg suite optional")
    def test_v05_real_media_short_long_and_no_audio(self):
        for seconds in (0.125, 2.0, 0.0):
            with self.subTest(seconds=seconds), tempfile.TemporaryDirectory() as folder:
                engine, body = _storyboard(folder, seconds)
                result = engine.generate(body)
                asset = result["asset"]
                self.assertTrue(result["ok"])
                self.assertTrue(engine.assets.verify_integrity(asset["id"])["ok"])
                observed = _probe(engine.assets.resolve_path(asset["id"]))
                self.assertEqual(observed["video"], "h264")
                self.assertEqual((observed["width"], observed["height"]), (256, 256))
                self.assertEqual((observed["frames"], observed["fps"]), (12, 12))
                self.assertAlmostEqual(observed["duration_s"], 1, places=3)
                self.assertEqual(observed["audio"], "aac" if seconds else None)
                if seconds:
                    self.assertAlmostEqual(observed["audio_s"], 1, delta=0.045)
                    self.assertGreater(observed["peak"], 5000)
                    self.assertLess(observed["tail_peak"], 100 if seconds < 1 else 4000)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg suite optional")
    def test_v06_duration_uses_emitted_frames(self):
        result = self.engine.generate({**self.body, "fps": 6})
        asset = result["asset"]
        observed = _probe(self.engine.assets.resolve_path(asset["id"]))
        self.assertEqual(observed["frames"], 8)
        self.assertAlmostEqual(observed["duration_s"], 8 / 6, places=5)
        self.assertAlmostEqual(asset["meta"]["duration_s"], observed["duration_s"], places=5)
        self.assertAlmostEqual(observed["audio_s"], observed["duration_s"], delta=0.045)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg suite optional")
    def test_v07_native_export_boundary_only_synthetic_frames(self):
        # Supply only the external model boundary; exercise the actual shared encoder.
        model = SimpleNamespace(path="fixture", name="fake")
        self.engine.registry = SimpleNamespace(require=lambda _: model)
        frames = [Image.new("RGB", (256, 256), (i * 25, 0, 180)) for i in range(9)]

        def pipeline(**kwargs):
            return SimpleNamespace(frames=[frames])

        self.engine._video_pipe_cache["fixture|nano"] = pipeline, {}
        stub = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            Generator=lambda device: SimpleNamespace(manual_seed=lambda value: value),
        )
        modules = {"torch": stub, "diffusers": SimpleNamespace(DiffusionPipeline=object)}
        body = {**self.body, "generation_mode": "native_video", "num_frames": 9}
        with patch.dict(sys.modules, modules):
            asset = self.engine.generate(body)["asset"]
        observed = _probe(self.engine.assets.resolve_path(asset["id"]))
        self.assertEqual((observed["frames"], observed["fps"], observed["duration_s"]), (9, 12, 0.75))
        self.assertAlmostEqual(observed["audio_s"], 0.75, delta=0.045)
        self.assertEqual(asset["meta"]["duration_s"], 0.75)
        with (
            patch.dict(sys.modules, modules),
            patch("shutil.which", return_value=None),
            self.assertRaises(RuntimeError),
        ):
            self.engine.generate(body)
        self.assertEqual(len(self.engine.assets.list("video")), 1)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg suite optional")
    def test_v08_studio_http_and_real_codec_rejection(self):
        server = create_server(self.engine.cfg)
        self.addCleanup(server.studio_ctx.chat.close)
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.shutdown)

        def post(body):
            conn = HTTPConnection(*server.server_address, timeout=30)
            try:
                conn.request(
                    "POST", "/api/video/generate", json.dumps(body), {"Content-Type": "application/json"}
                )
                response = conn.getresponse()
                return response.status, json.loads(response.read())
            finally:
                conn.close()

        # libx264 cannot encode an odd width with yuv420p.
        status, error = post({**self.body, "width": 257})
        self.assertEqual(status, 500)
        self.assertFalse(error["ok"])
        self.assertNotIn("asset", error)
        (failure,) = server.studio_ctx.jobs.list()
        self.assertEqual((failure["state"], failure["artifact_id"]), ("FAILED", None))
        self.assert_no_video()
        status, result = post(self.body)
        self.assertEqual(status, 200)
        self.assertTrue(result["ok"])
        job = server.studio_ctx.jobs.get(result["job_id"])
        self.assertEqual((job["state"], job["artifact_id"]), ("SUCCEEDED", result["asset"]["id"]))
        self.assertTrue(result["quality_report"]["accepted"])
        output = server.studio_ctx.assets.resolve_path(job["artifact_id"])
        self.assertEqual(_probe(output)["frames"], 12)
        self.assertEqual(list(self.video_dir.iterdir()), [output])

    def test_v09_explicit_silent_preview_is_still_available(self):
        with patch("shutil.which", return_value=None):
            for fmt in ("gif", "webp"):
                asset = self.engine.generate({**self.body, "format": fmt, "audio_asset_id": ""})["asset"]
                with Image.open(self.engine.assets.resolve_path(asset["id"])) as decoded:
                    self.assertEqual(decoded.format.lower(), fmt)
                    self.assertEqual(decoded.n_frames, 12)

    def test_v10_partial_progress_and_invalid_container(self):
        for count, header in ((11, b"ftyp"), (12, b"nope")):

            def incomplete(command, *args, count=count, header=header, **kwargs):
                Path(command[-1]).write_bytes(b"0000" + header + b"." * 64)
                progress = f"frame={count}\nprogress=end\n".encode()
                return subprocess.CompletedProcess(command, 0, stdout=progress, stderr=b"")

            with (
                patch("shutil.which", return_value="ffmpeg"),
                patch("subprocess.run", side_effect=incomplete),
                self.assertRaises(RuntimeError),
            ):
                self.engine.generate(self.body)
            self.assert_no_video()
