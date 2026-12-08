"""Voice Studio Engine — Neural Voiceover (with pauses/speakers/SRT), Voice Changer DSP, Speech-to-Text.

Tool groups:
  * Neural Voiceover   — requires a local neural TTS model (VITS via transformers, or Piper voice).
                         Script markup: speakers, [pause 800], [pause 1.5s], [breath], [speed 1.2],
                         [pitch +2], [volume -3]; automatic punctuation pauses; SRT export; music bed with ducking.
  * Voice Changer      — pure DSP (no model): pitch, formant, robot, radio, telephone, whisper, monster,
                         chipmunk, cave echo, megaphone, alien + custom chains.
  * Speech-to-Text     — requires a local Whisper model: transcript + timed SRT subtitles.
"""

from __future__ import annotations

import base64
import io
import math
import os
import re
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..config import StudioConfig
from ..neural_bridge import accelerate_studio_model
from .asset_store import AssetStore
from .audio_engine import SR, _read_wav, _write_stereo_wav, equal_power_crossfade

# ======================================================================================
# DSP primitives (numpy / scipy only)
# ======================================================================================


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or len(x) < 2:
        return x.astype(np.float32)
    try:
        from scipy.signal import resample_poly

        g = math.gcd(int(sr_in), int(sr_out))
        return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)
    except Exception:
        n = int(len(x) * sr_out / sr_in)
        return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def time_stretch(x: np.ndarray, rate: float, sr: int = SR) -> np.ndarray:
    """WSOLA time-stretch (rate > 1 = faster/shorter) preserving pitch."""
    if abs(rate - 1.0) < 1e-3 or len(x) < 2048:
        return x.astype(np.float32)
    win = int(sr * 0.040)
    hop_out = win // 2
    hop_in = hop_out * rate
    tol = int(sr * 0.010)
    window = np.hanning(win).astype(np.float32)
    n_out = int(len(x) / rate) + win
    out = np.zeros(n_out + win, dtype=np.float32)
    norm = np.zeros_like(out)
    pos_in = 0.0
    pos_out = 0
    prev_tail = None
    xp = np.pad(x.astype(np.float32), (tol, win + tol + 2))
    while int(pos_in) + win + 2 * tol < len(xp) and pos_out + win < len(out):
        center = int(pos_in) + tol
        if prev_tail is None:
            best = center
        else:
            seg = xp[center - tol: center + tol + win]
            if len(seg) < win + 2 * tol:
                break
            corr = np.correlate(seg[: 2 * tol + hop_out], prev_tail, mode="valid")
            best = center - tol + int(np.argmax(corr)) if len(corr) else center
        frame = xp[best: best + win]
        if len(frame) < win:
            break
        out[pos_out: pos_out + win] += frame * window
        norm[pos_out: pos_out + win] += window
        prev_tail = xp[best + hop_out: best + hop_out + hop_out]
        if len(prev_tail) < hop_out:
            break
        pos_in += hop_in
        pos_out += hop_out
    norm[norm < 1e-3] = 1.0
    y = out / norm
    return y[: int(len(x) / rate)].astype(np.float32)


def pitch_shift(x: np.ndarray, semitones: float, sr: int = SR) -> np.ndarray:
    if abs(semitones) < 1e-3:
        return x.astype(np.float32)
    ratio = 2.0 ** (semitones / 12.0)
    stretched = time_stretch(x, 1.0 / ratio, sr)
    return resample(stretched, int(sr * ratio), sr)[: len(x)] if len(stretched) else x


def _stft(x: np.ndarray, n_fft: int = 1024, hop: int = 256):
    win = np.hanning(n_fft).astype(np.float32)
    pad = np.pad(x, (n_fft, n_fft))
    frames = 1 + (len(pad) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    return np.fft.rfft(pad[idx] * win, axis=1), win


def _istft(S: np.ndarray, win: np.ndarray, length: int, hop: int = 256) -> np.ndarray:
    n_fft = len(win)
    frames = np.fft.irfft(S, n=n_fft, axis=1) * win
    out = np.zeros(hop * (len(frames) - 1) + n_fft, dtype=np.float32)
    norm = np.zeros_like(out)
    for i, fr in enumerate(frames):
        out[i * hop: i * hop + n_fft] += fr
        norm[i * hop: i * hop + n_fft] += win ** 2
    norm[norm < 1e-6] = 1.0
    out /= norm
    return out[n_fft: n_fft + length]


def formant_shift(x: np.ndarray, factor: float) -> np.ndarray:
    """Vectorized spectral-envelope formant warp (5-10x faster than per-frame Python np.interp)."""
    if abs(factor - 1.0) < 1e-3 or len(x) < 2048:
        return x.astype(np.float32)
    S, win = _stft(x)
    mag = np.abs(S) + 1e-9
    phase = np.angle(S)
    logm = np.log(mag)
    cep = np.fft.irfft(logm, axis=1)
    lifter = 30
    cep[:, lifter:-lifter] = 0.0
    env = np.exp(np.fft.rfft(cep, axis=1).real[:, : mag.shape[1]])
    fine = mag / env
    n_bins = mag.shape[1]
    src = np.clip(np.arange(n_bins, dtype=np.float32) / float(factor), 0.0, n_bins - 1.0001)
    i0 = src.astype(np.int32)
    frac = (src - i0)[None, :]
    new_env = env[:, i0] * (1.0 - frac) + env[:, i0 + 1] * frac
    Y = fine * new_env * np.exp(1j * phase)
    return _istft(Y, win, len(x)).astype(np.float32)


def bandpass(x: np.ndarray, lo: float, hi: float, sr: int = SR) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    sos = butter(4, [max(20.0, lo), min(hi, sr / 2 - 100)], btype="band", fs=sr, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def reverb(x: np.ndarray, room_s: float = 1.2, mix: float = 0.3, sr: int = SR, seed: int = 3) -> np.ndarray:
    from scipy.signal import fftconvolve

    n = int(sr * room_s)
    rng = np.random.default_rng(seed)
    ir = rng.normal(0, 1, n).astype(np.float32) * np.exp(-np.linspace(0, 6.5, n)).astype(np.float32)
    ir /= np.sqrt(np.sum(ir ** 2)) + 1e-9
    wet = fftconvolve(x, ir)[: len(x)].astype(np.float32)
    return ((1 - mix) * x + mix * wet).astype(np.float32)


def echo(x: np.ndarray, delay_s: float = 0.28, feedback: float = 0.4, sr: int = SR) -> np.ndarray:
    d = int(delay_s * sr)
    y = x.astype(np.float32).copy()
    for i in range(1, 5):
        g = feedback ** i
        if d * i >= len(y):
            break
        y[d * i:] += x[: len(x) - d * i] * g
    return y


def whisperize(x: np.ndarray) -> np.ndarray:
    S, win = _stft(x)
    rng = np.random.default_rng(7)
    Y = np.abs(S) * np.exp(1j * rng.uniform(-np.pi, np.pi, S.shape))
    return _istft(Y, win, len(x)).astype(np.float32)


def soft_clip(x: np.ndarray, drive: float = 2.0) -> np.ndarray:
    return (np.tanh(x * drive) / np.tanh(drive)).astype(np.float32)


def _studio_room_tone(n: int, sr: int = SR, seed: int = 19, level: float = 0.00065) -> np.ndarray:
    """Warm -64 dBFS pink-filtered studio room tone preventing unnatural dead-digital silence dropouts."""
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = np.random.default_rng(seed)
    white = rng.normal(0.0, 1.0, n).astype(np.float32)
    # 1-pole low-pass warmth (~900 Hz corner) + smooth raised-cosine boundaries
    k = np.exp(-np.linspace(0.0, 4.0, 32, dtype=np.float32))
    k /= float(np.sum(k))
    pink = np.convolve(white, k, mode="same").astype(np.float32)
    peak = max(float(np.max(np.abs(pink))), 1e-6)
    tone = (pink / peak) * float(level)
    edge = min(256, n // 4)
    if edge >= 4:
        u = np.linspace(0.0, 1.0, edge, dtype=np.float32)
        c1 = 0.5 * (1.0 - np.cos(np.pi * u))
        tone[:edge] *= c1
        tone[-edge:] *= c1[::-1]
    return tone


def _lookahead_sidechain_duck(
    voice: np.ndarray,
    sr: int = SR,
    *,
    duck_db: float = -12.0,
    attack_ms: float = 16.0,
    release_ms: float = 220.0,
    lookahead_ms: float = 22.0,
) -> np.ndarray:
    """Asymmetric lookahead studio sidechain envelope follower (fast attack before speech, smooth musical release)."""
    n = len(voice)
    if n == 0:
        return np.ones(0, dtype=np.float32)
    la = max(0, min(n - 1, int(sr * lookahead_ms / 1000.0)))
    det = np.abs(voice).astype(np.float32)
    if la > 0:
        det = np.concatenate([det[la:], np.zeros(la, dtype=np.float32)])
    # Hop-downsampled follower (1 ms steps) for sub-millisecond Python execution on long scripts
    hop = max(1, sr // 1000)
    n_frames = int(math.ceil(n / hop))
    pad_len = n_frames * hop - n
    det_f = (np.pad(det, (0, pad_len)) if pad_len else det).reshape(n_frames, hop).max(axis=1)

    att_c = math.exp(-1.0 / max(1.0, attack_ms))
    rel_c = math.exp(-1.0 / max(1.0, release_ms))
    env_f = np.empty(n_frames, dtype=np.float32)
    cur = 0.0
    for i in range(n_frames):
        x_i = float(det_f[i])
        if x_i > cur:
            cur = att_c * cur + (1.0 - att_c) * x_i
        else:
            cur = rel_c * cur + (1.0 - rel_c) * x_i
        env_f[i] = cur

    env = np.interp(np.linspace(0, n_frames - 1, n), np.arange(n_frames), env_f).astype(np.float32)
    min_gain = 10.0 ** (float(duck_db) / 20.0)
    act = np.clip((env - 0.008) / 0.055, 0.0, 1.0)
    smooth_act = 0.5 * (1.0 - np.cos(np.pi * act))
    return (1.0 - (1.0 - min_gain) * smooth_act).astype(np.float32)


VOICE_PRESETS: Dict[str, Dict[str, Any]] = {
    "robot": {"label": "🤖 Robot", "ring_hz": 55, "formant": 1.0, "pitch": 0, "reverb": 0.1},
    "radio": {"label": "📻 Radio", "band": [400, 3600], "drive": 2.5, "noise": 0.006},
    "telephone": {"label": "☎ Telephone", "band": [300, 3400], "drive": 1.6},
    "monster": {"label": "👹 Monster", "pitch": -6, "formant": 0.78, "reverb": 0.25, "drive": 1.4},
    "chipmunk": {"label": "🐿 Chipmunk", "pitch": 7, "formant": 1.25},
    "female": {"label": "👩 Female-ish", "pitch": 4, "formant": 1.16},
    "male": {"label": "👨 Male-ish", "pitch": -4, "formant": 0.88},
    "child": {"label": "🧒 Child", "pitch": 6, "formant": 1.3},
    "giant": {"label": "🗿 Giant", "pitch": -9, "formant": 0.72, "reverb": 0.35},
    "whisper": {"label": "🤫 Whisper", "whisper": True, "band": [500, 9000]},
    "cave": {"label": "🕳 Cave Echo", "echo": [0.32, 0.45], "reverb": 0.45},
    "megaphone": {"label": "📢 Megaphone", "band": [600, 4200], "drive": 4.0, "reverb": 0.08},
    "alien": {"label": "👽 Alien", "pitch": 3, "ring_hz": 180, "formant": 1.35, "echo": [0.09, 0.35]},
    "demon": {"label": "😈 Demon (layered)", "pitch": -7, "formant": 0.8, "layer_octave": True, "reverb": 0.3},
}

# ======================================================================================
# Voiceover script parsing (speakers, pauses, prosody tags)
# ======================================================================================

TAG_RE = re.compile(r"\[(pause|breath|speed|pitch|volume)\s*[:=]?\s*([^\]]*)\]", re.IGNORECASE)
SPEAKER_RE = re.compile(r"^\s*([A-Za-zА-Яа-яЁё0-9_ \-]{1,24})\s*:\s+(.+)$")


@dataclass
class Segment:
    type: str  # speech | pause | breath
    text: str = ""
    speaker: str = "Narrator"
    ms: int = 0
    speed: float = 1.0
    pitch: float = 0.0
    gain_db: float = 0.0
    start_s: float = 0.0
    end_s: float = 0.0


def _parse_ms(val: str, default: int = 500) -> int:
    v = (val or "").strip().lower().replace(",", ".")
    if not v:
        return default
    try:
        if v.endswith("ms"):
            return int(float(v[:-2]))
        if v.endswith("s"):
            return int(float(v[:-1]) * 1000)
        f = float(v)
        return int(f * 1000) if f < 20 else int(f)
    except ValueError:
        return default


def parse_script(script: str, auto_pauses: bool = True, comma_ms: int = 180, sentence_ms: int = 420,
                 paragraph_ms: int = 900) -> List[Segment]:
    segs: List[Segment] = []
    speaker = "Narrator"
    speed, pitch, gain = 1.0, 0.0, 0.0
    paragraphs = re.split(r"\n\s*\n", script.strip())
    for p_i, para in enumerate(paragraphs):
        for raw_line in para.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            m = SPEAKER_RE.match(line)
            if m and not line.startswith("["):
                speaker = m.group(1).strip()
                line = m.group(2).strip()
            pos = 0
            for tm in TAG_RE.finditer(line + " "):
                chunk = line[pos: tm.start()]
                pos = tm.end()
                _emit_text(segs, chunk, speaker, speed, pitch, gain, auto_pauses, comma_ms, sentence_ms)
                tag, val = tm.group(1).lower(), tm.group(2)
                if tag == "pause":
                    segs.append(Segment("pause", ms=_parse_ms(val), speaker=speaker))
                elif tag == "breath":
                    segs.append(Segment("breath", ms=_parse_ms(val, 320), speaker=speaker))
                elif tag == "speed":
                    try:
                        speed = max(0.5, min(2.0, float(val or 1.0)))
                    except ValueError:
                        pass
                elif tag == "pitch":
                    try:
                        pitch = max(-12.0, min(12.0, float(val or 0)))
                    except ValueError:
                        pass
                elif tag == "volume":
                    try:
                        gain = max(-24.0, min(12.0, float(val or 0)))
                    except ValueError:
                        pass
            _emit_text(segs, line[pos:], speaker, speed, pitch, gain, auto_pauses, comma_ms, sentence_ms)
        if p_i < len(paragraphs) - 1:
            segs.append(Segment("pause", ms=paragraph_ms, speaker=speaker))
    return segs


def _emit_text(segs, text, speaker, speed, pitch, gain, auto_pauses, comma_ms, sentence_ms) -> None:
    text = text.strip()
    if not text:
        return
    if not auto_pauses:
        segs.append(Segment("speech", text=text, speaker=speaker, speed=speed, pitch=pitch, gain_db=gain))
        return
    # split on sentence & clause punctuation, keeping the delimiter
    parts = re.split(r"(\.\.\.|…|[.!?]+|[,;:—])", text)
    buf = ""
    for part in parts:
        if not part:
            continue
        if re.fullmatch(r"\.\.\.|…|[.!?]+|[,;:—]", part):
            buf += part
            if buf.strip(" ,;:—"):
                segs.append(Segment("speech", text=buf.strip(), speaker=speaker, speed=speed, pitch=pitch, gain_db=gain))
            buf = ""
            if part in ("...", "…"):
                segs.append(Segment("pause", ms=int(sentence_ms * 1.5), speaker=speaker))
            elif re.fullmatch(r"[.!?]+", part):
                segs.append(Segment("pause", ms=sentence_ms, speaker=speaker))
            else:
                segs.append(Segment("pause", ms=comma_ms, speaker=speaker))
        else:
            buf += part
    if buf.strip():
        segs.append(Segment("speech", text=buf.strip(), speaker=speaker, speed=speed, pitch=pitch, gain_db=gain))


def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(entries: List[Tuple[float, float, str]]) -> str:
    out = []
    for i, (a, b, txt) in enumerate(entries, 1):
        out.append(f"{i}\n{_srt_time(a)} --> {_srt_time(b)}\n{txt}\n")
    return "\n".join(out)


# ======================================================================================
# Engine
# ======================================================================================


class VoiceStudioEngine:
    def __init__(self, cfg: StudioConfig, assets: AssetStore, registry=None) -> None:
        self.cfg = cfg
        self.assets = assets
        self.registry = registry
        self._tts_cache: Dict[str, Any] = {}
        self._stt_cache: Dict[str, Any] = {}

    # ------------------------------------------------------------------ uploads
    def upload_audio(self, data_url: str, filename: str = "recording.wav") -> Dict[str, Any]:
        raw = base64.b64decode(data_url.split(",", 1)[1] if "," in data_url else data_url)
        out = self.assets.new_path("audio", "wav", prefix="voice_in")
        out.write_bytes(raw)
        with wave.open(str(out), "rb") as wf:  # validates WAV
            dur = wf.getnframes() / float(wf.getframerate())
        asset = self.assets.register("audio", out, title=f"🎙 {filename}", meta={"subtype": "recording", "duration_s": round(dur, 2)})
        return {"ok": True, "asset": asset}

    # ------------------------------------------------------------------ neural TTS backends
    def list_voices(self) -> Dict[str, Any]:
        voices = []
        if self.registry is not None:
            for m in self.registry.by_kind("tts"):
                voices.append({"id": m.id, "name": m.name, "backend": m.backend, "license": m.license,
                               "commercial_ok": m.commercial_ok, "neural": True,
                               "usable": m.fits and (m.backend != "piper" or self.registry.piper_available())})
        if os.name == "nt":
            voices.append({"id": "system:sapi", "name": "Windows system voice (not neural)", "backend": "sapi",
                           "license": "OS", "commercial_ok": True, "neural": False, "usable": True})
        return {"voices": voices}

    def _resolve_voice(self, voice_id: str, allow_system_fallback: bool = False):
        if voice_id == "system:sapi":
            if not allow_system_fallback:
                from ..models import ModelRequiredError

                raise ModelRequiredError(
                    "voice.neural_tts",
                    "tts",
                    "Neural Voiceover requires a dedicated local neural TTS model (Suno Bark Small, Meta MMS-TTS, or Piper) "
                    "to avoid mechanical OS speech. Open Models to download one, or explicitly enable 'Allow Mechanical OS Draft'.",
                )
            return None
        if self.registry is None:
            raise RuntimeError("Model registry unavailable")
        if voice_id:
            m = next((x for x in self.registry.by_kind("tts") if x.id == voice_id), None)
            if m is not None:
                return m
        return self.registry.require("voice.neural_tts")

    def _synth_bark(self, path: str, text: str, voice_preset: str = "") -> Tuple[np.ndarray, int]:
        import torch
        from transformers import AutoProcessor, BarkModel

        if path not in self._tts_cache:
            proc = AutoProcessor.from_pretrained(path)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32
            model = BarkModel.from_pretrained(path, torch_dtype=dtype).eval()
            model, info = accelerate_studio_model(model, self.cfg, modality="voice", model_id=f"bark:{Path(path).name}", device=device)
            self._tts_cache[path] = (proc, model, info["device"])
        proc, model, device = self._tts_cache[path]
        kwargs: Dict[str, Any] = {"return_tensors": "pt"}
        if voice_preset:
            kwargs["voice_preset"] = voice_preset
        inputs = proc(text, **kwargs).to(device)
        with torch.inference_mode():
            audio = model.generate(**inputs, do_sample=True)
        wav = audio[0].float().cpu().numpy()
        return wav.astype(np.float32), int(model.generation_config.sample_rate)

    def _synth_vits(self, path: str, text: str, speed: float) -> Tuple[np.ndarray, int]:
        import torch
        from transformers import AutoTokenizer, VitsModel

        if path not in self._tts_cache:
            tok = AutoTokenizer.from_pretrained(path)
            model = VitsModel.from_pretrained(path).eval()
            model, info = accelerate_studio_model(model, self.cfg, modality="voice", model_id=f"vits:{Path(path).name}")
            self._tts_cache[path] = (tok, model, info["device"])
        tok, model, dev = self._tts_cache[path]
        model.speaking_rate = float(speed)
        inputs = tok(text, return_tensors="pt").to(dev)
        if inputs["input_ids"].shape[-1] == 0:
            return np.zeros(1, dtype=np.float32), model.config.sampling_rate
        with torch.inference_mode():
            wav = model(**inputs).waveform[0].float().cpu().numpy()
        return wav.astype(np.float32), int(model.config.sampling_rate)

    def _synth_piper(self, path: str, text: str, speed: float) -> Tuple[np.ndarray, int]:
        fd, tmp_s = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        tmp = Path(tmp_s)
        try:
            try:
                from piper import PiperVoice  # type: ignore

                key = f"piper:{path}"
                if key not in self._tts_cache:
                    self._tts_cache[key] = PiperVoice.load(path)
                voice = self._tts_cache[key]
                with wave.open(str(tmp), "wb") as wf:
                    try:
                        from piper import SynthesisConfig  # type: ignore

                        voice.synthesize_wav(text, wf, syn_config=SynthesisConfig(length_scale=1.0 / max(0.3, speed)))
                    except ImportError:
                        voice.synthesize(text, wf, length_scale=1.0 / max(0.3, speed))
            except ImportError:
                subprocess.run(["piper", "-m", path, "-f", str(tmp), "--length_scale", str(1.0 / max(0.3, speed))],
                               input=text.encode("utf-8"), capture_output=True, timeout=120, check=True)
            left, _right, sr = _read_wav(tmp)
            return left, sr
        finally:
            tmp.unlink(missing_ok=True)

    def _synth_sapi(self, text: str, speed: float) -> Tuple[np.ndarray, int]:
        fd, tmp_s = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        tmp = Path(tmp_s)
        try:
            rate = int(max(-10, min(10, round((speed - 1.0) * 10))))
            safe = text.replace("'", "''")
            ps = ("Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                  f"$s.Rate={rate}; $s.SetOutputToWaveFile('{tmp}'); $s.Speak('{safe}'); $s.Dispose()")
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=60)
            left, _r, sr = _read_wav(tmp)
            return left, sr
        finally:
            tmp.unlink(missing_ok=True)

    def _synth_cloud_tts(self, text: str, speed: float) -> Tuple[np.ndarray, int]:
        import json
        import urllib.request

        base = (self.cfg.cloud_audio_url or self.cfg.cloud_base_url).rstrip("/")
        url = f"{base}/audio/speech"
        payload = {
            "model": self.cfg.cloud_tts_model or "tts-1",
            "voice": "alloy",
            "input": text,
            "speed": float(speed),
            "response_format": "wav",
        }
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.cfg.cloud_api_key}"},
        )
        fd, tmp_s = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        tmp = Path(tmp_s)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                tmp.write_bytes(resp.read())
            left, _r, sr = _read_wav(tmp)
            return left, sr
        finally:
            tmp.unlink(missing_ok=True)

    def _synth(self, voice, text: str, speed: float, voice_preset: str = "") -> np.ndarray:
        if voice is None:
            wav, sr = self._synth_sapi(text, speed)
        elif voice.backend == "cloud-openai-api":
            wav, sr = self._synth_cloud_tts(text, speed)
        elif voice.backend == "transformers-bark":
            wav, sr = self._synth_bark(voice.path, text, voice_preset=voice_preset)
            if abs(speed - 1.0) > 0.03:
                wav = time_stretch(wav, speed, sr)
        elif voice.backend == "transformers-vits":
            wav, sr = self._synth_vits(voice.path, text, speed)
        elif voice.backend == "piper":
            wav, sr = self._synth_piper(voice.path, text, speed)
        else:
            raise RuntimeError(f"Unsupported TTS backend: {voice.backend}")
        return resample(wav, sr, SR)

    # ------------------------------------------------------------------ voiceover
    def preview_script(self, params: Dict[str, Any]) -> Dict[str, Any]:
        segs = parse_script(
            params.get("script", ""),
            auto_pauses=bool(params.get("auto_pauses", True)),
            comma_ms=int(params.get("comma_ms", 180)),
            sentence_ms=int(params.get("sentence_ms", 420)),
            paragraph_ms=int(params.get("paragraph_ms", 900)),
        )
        speakers = sorted({s.speaker for s in segs if s.type == "speech"})
        total_pause = sum(s.ms for s in segs if s.type != "speech")
        return {"segments": [s.__dict__ for s in segs], "speakers": speakers, "pause_ms_total": total_pause,
                "speech_segments": sum(1 for s in segs if s.type == "speech")}

    def voiceover(self, params: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        script = (params.get("script") or "").strip()
        if not script:
            raise ValueError("Script is empty")
        segs = parse_script(
            script,
            auto_pauses=bool(params.get("auto_pauses", True)),
            comma_ms=int(params.get("comma_ms", 180)),
            sentence_ms=int(params.get("sentence_ms", 420)),
            paragraph_ms=int(params.get("paragraph_ms", 900)),
        )
        default_voice_id = params.get("voice_id", "")
        allow_system = bool(params.get("allow_system_fallback", False))
        voice_preset = str(params.get("voice_preset", "") or "")
        global_speed = float(params.get("speed", 1.0))
        global_pitch = float(params.get("pitch", 0.0))
        speaker_map: Dict[str, Dict[str, Any]] = params.get("speakers") or {}

        voice_objs: Dict[str, Any] = {}

        def voice_for(spk: str):
            cfg_s = speaker_map.get(spk, {})
            vid = cfg_s.get("voice_id") or default_voice_id
            if vid not in voice_objs:
                voice_objs[vid] = self._resolve_voice(vid, allow_system_fallback=allow_system)
            return voice_objs[vid], cfg_s

        rng = np.random.default_rng(11)
        crossfade_ms = max(0, min(120, int(params.get("crossfade_ms", 24))))
        xf_samples = int(SR * crossfade_ms / 1000.0)
        natural_room = bool(params.get("natural_room_tone", True))
        voice_track = np.zeros(0, dtype=np.float32)
        subs: List[Tuple[float, float, str]] = []
        neural_used = set()

        def _append_piece(seg_wav: np.ndarray) -> Tuple[float, float]:
            nonlocal voice_track
            if len(voice_track) == 0:
                voice_track = seg_wav.astype(np.float32)
                return 0.0, len(voice_track) / SR
            eff_xf = min(xf_samples, len(voice_track) // 2, len(seg_wav) // 2)
            start_t = (len(voice_track) - eff_xf) / SR
            voice_track = equal_power_crossfade(voice_track, seg_wav, eff_xf)
            return start_t, len(voice_track) / SR

        for seg_idx, s in enumerate(segs):
            if s.type == "pause":
                n = int(SR * s.ms / 1000)
                pause_wav = _studio_room_tone(n, SR, seed=19 + seg_idx) if natural_room else np.zeros(n, dtype=np.float32)
                _append_piece(pause_wav)
                continue
            if s.type == "breath":
                n = int(SR * s.ms / 1000)
                br = rng.normal(0, 0.011, n).astype(np.float32)
                br = bandpass(br, 850, 4600) * np.hanning(n).astype(np.float32) * 2.0
                _append_piece(br)
                continue
            voice, spk_cfg = voice_for(s.speaker)
            spd = global_speed * s.speed * float(spk_cfg.get("speed", 1.0))
            wav = self._synth(voice, s.text, spd, voice_preset=voice_preset)
            neural_used.add(voice.name if voice else "system")
            pt = global_pitch + s.pitch + float(spk_cfg.get("pitch", 0.0))
            if abs(pt) > 0.01:
                wav = pitch_shift(wav, pt)
            g = s.gain_db + float(spk_cfg.get("gain_db", 0.0))
            if abs(g) > 0.01:
                wav = wav * (10 ** (g / 20.0))
            # Trim excess silence while keeping natural consonant pre-onset & vowel decay tail
            nz = np.where(np.abs(wav) > 0.008)[0]
            if len(nz):
                wav = wav[max(0, nz[0] - int(0.014 * SR)): min(len(wav), nz[-1] + int(0.035 * SR))]
            fade = min(int(0.018 * SR), len(wav) // 4)
            if fade >= 4:
                u_f = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                c1 = 0.5 * (1.0 - np.cos(np.pi * u_f))
                wav[:fade] *= c1
                wav[-fade:] *= c1[::-1]
            start, end = _append_piece(wav.astype(np.float32))
            label = f"{s.speaker}: {s.text}" if len(speaker_map) > 1 or s.speaker != "Narrator" else s.text
            subs.append((round(start, 3), round(end, 3), label))

        if len(voice_track) == 0:
            voice_track = np.zeros(SR, dtype=np.float32)
        peak = float(np.max(np.abs(voice_track))) or 1.0
        voice_track = voice_track * (0.89 / peak)
        left = voice_track.copy()
        right = voice_track.copy()

        # Optional music bed with asymmetric lookahead studio sidechain ducking
        bg_id = params.get("bg_asset_id") or ""
        if bg_id:
            p = self.assets.resolve_path(bg_id)
            if p:
                bl, br_, bsr = _read_wav(p)
                bl, br_ = resample(bl, bsr, SR), resample(br_, bsr, SR)
                # Loop background bed with equal-power seam if shorter than voiceover
                loop_xf = min(int(0.35 * SR), len(bl) // 4)
                cur_bl, cur_br = bl, br_
                while len(cur_bl) < len(voice_track) and len(bl) > 0:
                    cur_bl = equal_power_crossfade(cur_bl, bl, loop_xf)
                    cur_br = equal_power_crossfade(cur_br, br_, loop_xf)
                bl = cur_bl[: len(voice_track)]
                br_ = cur_br[: len(voice_track)]
                duck_db = float(params.get("duck_db", -12.0))
                duck = _lookahead_sidechain_duck(voice_track, SR, duck_db=duck_db)
                bg_gain = 10 ** (float(params.get("bg_gain_db", -14.0)) / 20.0)
                left = left + bl * duck * bg_gain
                right = right + br_ * duck * bg_gain

        out = self.assets.new_path("audio", "wav", prefix="voiceover")
        _write_stereo_wav(out, left, right, SR)
        srt_path = out.with_suffix(".srt")
        srt_path.write_text(build_srt(subs), encoding="utf-8")
        asset = self.assets.register(
            "audio", out, title=f"🗣 Voiceover: {script[:30]}", prompt=script,
            meta={
                "subtype": "voiceover",
                "duration_s": round(len(left) / SR, 2),
                "segments": len(segs),
                "speech_segments": len(subs),
                "voices": sorted(neural_used),
                "srt_url": f"/assets/audio/{srt_path.name}",
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
        )
        return {"ok": True, "asset": asset, "subtitles": [{"start": a, "end": b, "text": t} for a, b, t in subs]}

    # ------------------------------------------------------------------ voice changer
    def change_voice(self, params: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        src = self.assets.resolve_path(params.get("asset_id", ""))
        if not src:
            raise FileNotFoundError("Record or upload a voice clip first")
        left, right, sr = _read_wav(src)
        x = resample((left + right) * 0.5, sr, SR)
        preset = dict(VOICE_PRESETS.get(params.get("preset", ""), {}))
        # custom overrides from UI sliders
        for k in ("pitch", "formant", "reverb", "drive", "ring_hz", "noise"):
            if params.get(k) not in (None, ""):
                preset[k] = float(params[k])
        if params.get("echo_on"):
            preset["echo"] = [float(params.get("echo_delay", 0.25)), float(params.get("echo_feedback", 0.4))]

        y = x.copy()
        pitch = float(preset.get("pitch", 0.0))
        formant = float(preset.get("formant", 1.0))
        if abs(pitch) > 0.01:
            y = pitch_shift(y, pitch)
            # keep natural timbre unless a formant change is requested explicitly
            ratio = 2 ** (pitch / 12.0)
            formant = formant / ratio if params.get("preserve_formants", True) and "formant" not in params else formant
            if "formant" in VOICE_PRESETS.get(params.get("preset", ""), {}) and "formant" not in params:
                formant = float(preset["formant"]) / ratio
        if abs(formant - 1.0) > 0.01:
            y = formant_shift(y, formant)
        if preset.get("layer_octave"):
            y = 0.7 * y + 0.45 * pitch_shift(y, -12)
        if preset.get("whisper"):
            y = whisperize(y)
        if preset.get("ring_hz"):
            t = np.arange(len(y), dtype=np.float32) / SR
            y = y * np.sin(2 * np.pi * float(preset["ring_hz"]) * t).astype(np.float32) * 1.4
        if preset.get("band"):
            lo, hi = preset["band"]
            y = bandpass(y, lo, hi)
        if preset.get("drive"):
            y = soft_clip(y / (np.max(np.abs(y)) + 1e-9), float(preset["drive"]))
        if preset.get("noise"):
            y = y + np.random.default_rng(5).normal(0, float(preset["noise"]), len(y)).astype(np.float32)
        if preset.get("echo"):
            d, fb = preset["echo"]
            y = echo(y, float(d), float(fb))
        if preset.get("reverb"):
            y = reverb(y, mix=float(preset["reverb"]))
        mix = float(params.get("dry_wet", 1.0))
        if mix < 0.999:
            n = min(len(x), len(y))
            y = (1 - mix) * x[:n] + mix * y[:n]

        out = self.assets.new_path("audio", "wav", prefix=f"vc_{params.get('preset') or 'custom'}")
        _write_stereo_wav(out, y, y, SR)
        asset = self.assets.register(
            "audio", out, title=f"🎭 {VOICE_PRESETS.get(params.get('preset', ''), {}).get('label', 'Custom voice')}",
            meta={"subtype": "voice_changer", "source_id": params.get("asset_id"), "preset": params.get("preset"),
                  "duration_s": round(len(y) / SR, 2), "elapsed_s": round(time.perf_counter() - t0, 2)},
        )
        return {"ok": True, "asset": asset}

    # ------------------------------------------------------------------ speech-to-text
    def transcribe(self, params: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        model = self.registry.require("voice.stt") if self.registry else None
        src = self.assets.resolve_path(params.get("asset_id", ""))
        if not src:
            raise FileNotFoundError("Audio asset not found")
        left, right, sr = _read_wav(src)
        audio16 = resample((left + right) * 0.5, sr, 16000)
        from transformers import pipeline

        if model.path not in self._stt_cache:
            import torch

            device = 0 if torch.cuda.is_available() else -1
            asr_pipe = pipeline("automatic-speech-recognition", model=model.path, device=device, chunk_length_s=30)
            if hasattr(asr_pipe, "model"):
                accelerate_studio_model(
                    asr_pipe.model, self.cfg, modality="voice", model_id=f"whisper:{model.name}",
                    device="cuda:0" if device == 0 else "cpu",
                )
            self._stt_cache[model.path] = asr_pipe
        asr = self._stt_cache[model.path]
        gen_kwargs = {"task": "transcribe"}
        if params.get("language") and params["language"] != "auto":
            gen_kwargs["language"] = params["language"]
        res = asr({"raw": audio16, "sampling_rate": 16000}, return_timestamps=True, generate_kwargs=gen_kwargs)
        chunks = res.get("chunks") or [{"timestamp": (0.0, len(audio16) / 16000), "text": res.get("text", "")}]
        entries = []
        for c in chunks:
            a, b = c.get("timestamp") or (0.0, None)
            a = float(a or 0.0)
            b = float(b if b is not None else a + 2.0)
            if c.get("text", "").strip():
                entries.append((a, b, c["text"].strip()))
        srt = build_srt(entries)
        srt_path = src.with_suffix(".srt")
        srt_path.write_text(srt, encoding="utf-8")
        return {"ok": True, "text": res.get("text", "").strip(), "srt": srt,
                "srt_url": f"/assets/audio/{srt_path.name}", "model": model.name,
                "elapsed_s": round(time.perf_counter() - t0, 2)}
