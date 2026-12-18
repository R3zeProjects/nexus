"""Audio & Music Studio Engine (v0.4.0) — Neural MusicGen/ACE-Step, Modal Physics, Synth & Seamless Crossfades."""

from __future__ import annotations

import hashlib
import math
import os
import subprocess
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from ..config import StudioConfig
from ..neural_bridge import accelerate_studio_model
from .asset_store import AssetStore

SR = 44100

SCALES = {
    "Am": [220.00, 246.94, 261.63, 293.66, 329.63, 349.23, 392.00],
    "Cm": [261.63, 293.66, 311.13, 349.23, 392.00, 415.30, 466.16],
    "Dm": [293.66, 329.63, 349.23, 392.00, 440.00, 466.16, 523.25],
    "Em": [164.81, 185.00, 196.00, 220.00, 246.94, 261.63, 293.66],
    "Fmaj": [174.61, 196.00, 220.00, 233.08, 261.63, 293.66, 329.63],
    "Gmaj": [196.00, 220.00, 246.94, 261.63, 293.66, 329.63, 369.99],
}


def equal_power_crossfade(seg_a: np.ndarray, seg_b: np.ndarray, crossfade_samples: int) -> np.ndarray:
    """Stitch two 1D audio segments with constant-power raised-cosine transition (cos^2 + sin^2 == 1.0)."""
    a = np.asarray(seg_a, dtype=np.float32)
    b = np.asarray(seg_b, dtype=np.float32)
    if len(a) == 0:
        return b.copy()
    if len(b) == 0:
        return a.copy()
    xf = max(0, min(int(crossfade_samples), len(a) // 2, len(b) // 2))
    if xf < 4:
        return np.concatenate([a, b]).astype(np.float32)
    u = np.linspace(0.0, 1.0, xf, dtype=np.float32)
    gain_a = np.cos(0.5 * np.pi * u).astype(np.float32)
    gain_b = np.sin(0.5 * np.pi * u).astype(np.float32)
    mid = a[-xf:] * gain_a + b[:xf] * gain_b
    return np.concatenate([a[:-xf], mid, b[xf:]]).astype(np.float32)


def soft_master_limit(
    left: np.ndarray,
    right: np.ndarray,
    *,
    ceiling: float = 0.92,
    knee: float = 0.76,
    sr: int = SR,
) -> Tuple[np.ndarray, np.ndarray]:
    """Natural studio true-peak soft-knee limiter with DC removal and 6 ms C^1 raised-cosine edge declick."""
    l_clean = np.asarray(left, dtype=np.float32).copy()
    r_clean = np.asarray(right, dtype=np.float32).copy()
    if len(l_clean) > 32:
        l_clean -= float(np.mean(l_clean))
        r_clean -= float(np.mean(r_clean))
    peak = max(float(np.max(np.abs(l_clean))) if len(l_clean) else 0.0,
               float(np.max(np.abs(r_clean))) if len(r_clean) else 0.0, 1e-6)
    # Normalize gently if signal is hot or very quiet, then apply smooth tanh knee above `knee`
    if peak > ceiling:
        pre = (ceiling * 1.08) / peak
        l_clean *= pre
        r_clean *= pre
    headroom = max(ceiling - knee, 1e-3)
    for ch in (l_clean, r_clean):
        mag = np.abs(ch)
        over = mag > knee
        if np.any(over):
            excess = (mag[over] - knee) / headroom
            ch[over] = np.sign(ch[over]) * (knee + headroom * np.tanh(excess))
    # 6 ms C^1 raised-cosine micro-fade at boundary endpoints to eliminate zero-crossing clicks
    edge = min(max(4, int(0.006 * sr)), len(l_clean) // 8)
    if edge >= 4:
        u = np.linspace(0.0, 1.0, edge, dtype=np.float32)
        c1 = 0.5 * (1.0 - np.cos(np.pi * u))
        l_clean[:edge] *= c1
        r_clean[:edge] *= c1
        l_clean[-edge:] *= c1[::-1]
        r_clean[-edge:] *= c1[::-1]
    return l_clean, r_clean


def _write_stereo_wav(path: Path, left: np.ndarray, right: np.ndarray, sr: int = SR) -> None:
    l_lim, r_lim = soft_master_limit(left, right, ceiling=0.92, sr=sr)
    peak = max(float(np.max(np.abs(l_lim))) if len(l_lim) else 0.0,
               float(np.max(np.abs(r_lim))) if len(r_lim) else 0.0, 1e-6)
    scale = min(0.92 / peak, 1.0) if peak > 0.92 else (min(0.88 / peak, 2.5) if peak < 0.25 else 1.0)
    l16 = np.clip(l_lim * scale * 32767.0, -32768, 32767).astype(np.int16)
    r16 = np.clip(r_lim * scale * 32767.0, -32768, 32767).astype(np.int16)
    interleaved = np.empty(l16.size * 2, dtype=np.int16)
    interleaved[0::2] = l16
    interleaved[1::2] = r16
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())


def _read_wav(path: Path):
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch == 2:
        left = arr[0::2]
        right = arr[1::2]
    else:
        left = arr
        right = arr.copy()
    return left, right, sr


def _resample_linear_or_poly(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or len(x) < 2:
        return x.astype(np.float32)
    try:
        from scipy.signal import resample_poly

        g = math.gcd(int(sr_in), int(sr_out))
        return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)
    except Exception:
        n = max(2, int(len(x) * sr_out / sr_in))
        return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


class AudioStudioEngine:
    """Neural MusicGen/ACE-Step accelerator, Modal Physics synth, SFX designer, and seamless Crossfade Mixer."""

    MOODS = ["cyberpunk", "lofi", "cinematic", "ambient", "synthwave"]
    SFX_TYPES = ["laser", "explosion", "rain", "sci_fi_hum", "chime", "ui_click", "powerup", "wind"]

    def __init__(self, cfg: StudioConfig, assets: AssetStore, registry=None) -> None:
        self.cfg = cfg
        self.assets = assets
        self.registry = registry
        self._music_model_cache: Dict[str, Any] = {}

    def generate_music(self, params: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        prompt = (params.get("prompt") or "Midnight cyberpunk synthwave groove").strip()
        generation_mode = (params.get("generation_mode") or "neural_music").lower()
        mood = (params.get("mood") or "cyberpunk").lower()
        key = params.get("key") or "Am"
        bpm = max(60, min(170, int(params.get("bpm", 112))))
        duration_s = max(2.0, min(30.0, float(params.get("duration_s", 8.0))))

        if generation_mode == "modal_physics":
            return self.generate_modal(params)

        if generation_mode == "neural_music":
            model = self.registry.require("audio.neural_music") if self.registry else None
            if model is None:
                from ..models import ModelRequiredError

                raise ModelRequiredError(
                    "audio.neural_music",
                    "audio",
                    "Neural Music Generation requires a local neural music model (Meta MusicGen Small or ACE-Step v1 3.5B). "
                    "Open Models to download one, or switch Engine Mode to 'Procedural Studio Synth' / 'Modal Physics'.",
                )
            return self._generate_neural_music(model, params, prompt, mood, key, bpm, duration_s, t0)

        return self._generate_procedural_synth(prompt, mood, key, bpm, duration_s, t0)

    def _generate_neural_music(
        self,
        model: Any,
        params: Dict[str, Any],
        prompt: str,
        mood: str,
        key: str,
        bpm: int,
        duration_s: float,
        t0: float,
    ) -> Dict[str, Any]:
        """Run a real neural music model (MusicGen via transformers) compressed & streamed by nexus-simple v0.4.0."""
        import torch
        from transformers import AutoProcessor, MusicgenForConditionalGeneration

        spec = params.get("spec") or getattr(self.cfg, "image_spec", "ultra:hq")
        cache_key = f"{model.path}|{spec}"
        if cache_key not in self._music_model_cache:
            proc = AutoProcessor.from_pretrained(model.path)
            net = MusicgenForConditionalGeneration.from_pretrained(model.path).eval()
            net, accel_info = accelerate_studio_model(
                net, self.cfg, spec=spec, modality="audio", model_id=model.name
            )
            self._music_model_cache[cache_key] = (proc, net, accel_info)
        proc, net, accel_info = self._music_model_cache[cache_key]

        dev = accel_info["device"]
        full_prompt = f"{prompt}, {mood} mood, key of {key}, {bpm} bpm, high fidelity natural studio mix"
        model_sr = int(getattr(net.config, "audio_encoder", net.config).sampling_rate)
        # MusicGen generates ~50 tokens per second of audio; stitch windows >10s with equal-power crossfade
        win_s = min(duration_s, 10.0)
        xfade_s = 0.65
        hop_s = max(2.0, win_s - xfade_s)
        n_wins = max(1, int(math.ceil(max(0.0, duration_s - xfade_s) / hop_s)))

        stitched_l = np.zeros(0, dtype=np.float32)
        stitched_r = np.zeros(0, dtype=np.float32)
        for w_idx in range(n_wins):
            rem_s = duration_s if n_wins == 1 else min(win_s, duration_s - w_idx * hop_s + xfade_s)
            max_new_tokens = max(64, int(round(rem_s * 50.0)))
            inputs = proc(text=[full_prompt], padding=True, return_tensors="pt").to(dev)
            with torch.inference_mode():
                wav_out = net.generate(**inputs, do_sample=True, guidance_scale=3.0, max_new_tokens=max_new_tokens)
            wav_np = wav_out[0].float().cpu().numpy()
            if wav_np.ndim == 1:
                wl, wr = wav_np, wav_np.copy()
            elif wav_np.shape[0] >= 2:
                wl, wr = wav_np[0], wav_np[1]
            else:
                wl, wr = wav_np[0], wav_np[0].copy()
            wl = _resample_linear_or_poly(wl, model_sr, SR)
            wr = _resample_linear_or_poly(wr, model_sr, SR)
            xf_n = int(xfade_s * SR)
            stitched_l = equal_power_crossfade(stitched_l, wl, xf_n) if len(stitched_l) else wl
            stitched_r = equal_power_crossfade(stitched_r, wr, xf_n) if len(stitched_r) else wr

        target_n = int(duration_s * SR)
        if len(stitched_l) > target_n:
            stitched_l = stitched_l[:target_n]
            stitched_r = stitched_r[:target_n]

        # Natural C^1 raised-cosine fade-out tail (0.35s)
        tail_n = min(int(0.35 * SR), len(stitched_l) // 4)
        if tail_n > 8:
            u = np.linspace(0.0, 1.0, tail_n, dtype=np.float32)
            fade = 0.5 * (1.0 + np.cos(np.pi * u))
            stitched_l[-tail_n:] *= fade
            stitched_r[-tail_n:] *= fade

        out_path = self.assets.new_path("audio", "wav", prefix="neural_music")
        _write_stereo_wav(out_path, stitched_l, stitched_r, SR)
        asset = self.assets.register(
            kind="audio",
            path=out_path,
            title=f"Neural: {prompt[:28]}",
            prompt=prompt,
            meta={
                "subtype": "neural_music",
                "generation_mode": "neural_music",
                "model": model.name,
                "accelerator": accel_info,
                "mood": mood,
                "key": key,
                "bpm": bpm,
                "duration_s": round(len(stitched_l) / SR, 2),
                "sample_rate": SR,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
        )
        return {"ok": True, "asset": asset}

    def _generate_procedural_synth(
        self, prompt: str, mood: str, key: str, bpm: int, duration_s: float, t0: float
    ) -> Dict[str, Any]:
        seed = int.from_bytes(hashlib.sha256(f"{prompt}|{mood}|{key}".encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)

        n_samples = int(SR * duration_s)
        scale = SCALES.get(key, SCALES["Am"])

        left = np.zeros(n_samples, dtype=np.float32)
        right = np.zeros(n_samples, dtype=np.float32)

        beat_s = 60.0 / bpm
        bar_s = beat_s * 4.0
        xfade_bar_s = min(0.28, bar_s * 0.15)

        # 1. Warm Stereo Pad Chords with overlapping C^1 raised-cosine bar transitions (zero chord-boundary clicks)
        prog = [0, 5, 2, 6]
        for bar_idx in range(int(math.ceil(duration_s / bar_s))):
            s0 = max(0, int((bar_idx * bar_s - (xfade_bar_s if bar_idx > 0 else 0.0)) * SR))
            s1 = min(n_samples, int(((bar_idx + 1) * bar_s + xfade_bar_s) * SR))
            if s0 >= s1:
                break
            seg_len = s1 - s0
            lt = np.arange(seg_len, dtype=np.float32) / SR
            att_n = min(max(8, int(0.26 * SR)), seg_len // 3)
            rel_n = min(max(8, int(0.32 * SR)), seg_len // 3)
            env = np.ones(seg_len, dtype=np.float32)
            env[:att_n] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, att_n, dtype=np.float32)))
            env[-rel_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, rel_n, dtype=np.float32)))

            root_idx = prog[bar_idx % len(prog)]
            chord = [scale[root_idx % 7], scale[(root_idx + 2) % 7], scale[(root_idx + 4) % 7]]
            pad_l = np.zeros_like(lt)
            pad_r = np.zeros_like(lt)
            for f in chord:
                pad_l += np.sin(2 * math.pi * f * lt) + 0.35 * np.sin(2 * math.pi * f * 1.004 * lt)
                pad_r += np.sin(2 * math.pi * f * 0.996 * lt) + 0.35 * np.sin(2 * math.pi * f * 2.0 * lt)
            gain = 0.15 if mood != "ambient" else 0.22
            left[s0:s1] += pad_l * env * gain
            right[s0:s1] += pad_r * env * gain

            bass_f = chord[0] * 0.5
            bass = np.sin(2 * math.pi * bass_f * lt) * (0.26 if mood != "ambient" else 0.15)
            left[s0:s1] += bass * env
            right[s0:s1] += bass * env

        # 2. Melodic Arpeggiator with smooth raised-cosine note attacks
        step_s = beat_s * (0.5 if mood in ("lofi", "ambient", "cinematic") else 0.25)
        n_steps = int(duration_s / step_s)
        arp_pattern = [0, 2, 4, 6, 4, 2, 5, 3]
        for st in range(n_steps):
            if mood == "ambient" and rng.random() < 0.45:
                continue
            s0 = int(st * step_s * SR)
            note_len = int(min(step_s * 1.4, duration_s - st * step_s) * SR)
            s1 = min(n_samples, s0 + note_len)
            if s0 >= s1:
                break
            lt = np.arange(s1 - s0, dtype=np.float32) / SR
            deg = arp_pattern[(st + int(rng.integers(0, 2))) % len(arp_pattern)]
            freq = scale[deg % 7] * (2.0 if mood in ("cyberpunk", "synthwave") else 1.0)
            att = 0.5 * (1.0 - np.cos(np.pi * np.clip(lt / 0.012, 0.0, 1.0)))
            env = att * np.exp(-lt * (7.2 if mood in ("cyberpunk", "synthwave") else 4.0))
            if mood in ("cyberpunk", "synthwave"):
                sig = (2.0 * ((freq * lt) % 1.0) - 1.0) * 0.42 + np.sin(2 * math.pi * freq * lt) * 0.58
            else:
                sig = np.sin(2 * math.pi * freq * lt) + 0.22 * np.sin(4 * math.pi * freq * lt)
            pan = 0.5 + 0.35 * math.sin(st * 0.9)
            left[s0:s1] += sig * env * 0.18 * (1.0 - pan * 0.5)
            right[s0:s1] += sig * env * 0.18 * (0.5 + pan * 0.5)

        # 3. Drums (Kick + Snare + Hi-Hat) except pure ambient
        if mood != "ambient":
            n_beats = int(duration_s / beat_s)
            for b in range(n_beats):
                s0 = int(b * beat_s * SR)
                if b % 2 == 0 or mood in ("cyberpunk", "synthwave"):
                    klen = min(int(0.18 * SR), n_samples - s0)
                    if klen > 0:
                        kt = np.arange(klen, dtype=np.float32) / SR
                        kfreq = 140.0 * np.exp(-kt * 26.0) + 42.0
                        kick = np.sin(2 * math.pi * np.cumsum(kfreq) / SR) * np.exp(-kt * 16.0) * 0.46
                        left[s0:s0 + klen] += kick
                        right[s0:s0 + klen] += kick
                if b % 2 == 1:
                    slen = min(int(0.14 * SR), n_samples - s0)
                    if slen > 0:
                        st_arr = np.arange(slen, dtype=np.float32) / SR
                        snare = (
                            rng.normal(0, 1, slen).astype(np.float32) * 0.65
                            + np.sin(2 * math.pi * 190 * st_arr) * 0.35
                        ) * np.exp(-st_arr * 22.0) * 0.24
                        left[s0:s0 + slen] += snare
                        right[s0:s0 + slen] += snare
                h0 = int((b + 0.5) * beat_s * SR)
                hlen = min(int(0.045 * SR), n_samples - h0)
                if hlen > 0 and h0 < n_samples:
                    ht = np.arange(hlen, dtype=np.float32) / SR
                    hat = rng.normal(0, 1, hlen).astype(np.float32) * np.exp(-ht * 65.0) * 0.10
                    left[h0:h0 + hlen] += hat * 0.85
                    right[h0:h0 + hlen] += hat * 1.15

        # 4. Stereo ping-pong echo + smooth C^1 raised-cosine fade out
        delay_n = int(beat_s * 0.75 * SR)
        if delay_n < n_samples:
            left[delay_n:] += right[:-delay_n] * 0.23
            right[delay_n:] += left[:-delay_n] * 0.21
        fade_n = min(int(0.40 * SR), n_samples // 4)
        if fade_n > 4:
            fade = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_n, dtype=np.float32)))
            left[-fade_n:] *= fade
            right[-fade_n:] *= fade

        out_path = self.assets.new_path("audio", "wav", prefix=f"music_{mood}")
        _write_stereo_wav(out_path, left, right, SR)
        asset = self.assets.register(
            kind="audio",
            path=out_path,
            title=f"{mood.title()} ({key} · {bpm} BPM)",
            prompt=prompt,
            meta={
                "subtype": "music",
                "generation_mode": "procedural_synth",
                "mood": mood,
                "key": key,
                "bpm": bpm,
                "duration_s": duration_s,
                "sample_rate": SR,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
        )
        return {"ok": True, "asset": asset}

    def generate_sfx(self, params: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        sfx_type = (params.get("sfx_type") or "laser").lower()
        duration_s = max(0.25, min(10.0, float(params.get("duration_s", 1.5))))
        n = int(SR * duration_s)
        t = np.arange(n, dtype=np.float32) / SR
        rng = np.random.default_rng(int(time.time() * 1000) % 2**31)

        if sfx_type == "laser":
            freq = 1600.0 * np.exp(-t * 6.5) + 120.0
            sig = np.sin(2 * math.pi * np.cumsum(freq) / SR) * np.exp(-t * 3.5)
        elif sfx_type == "explosion":
            noise = rng.normal(0, 1, n).astype(np.float32)
            kernel = np.ones(28, dtype=np.float32) / 28.0
            boom = np.convolve(noise, kernel, mode="same")
            sub = np.sin(2 * math.pi * 55.0 * t * np.exp(-t * 1.2))
            sig = (boom * 0.75 + sub * 0.5) * np.exp(-t * 2.2)
        elif sfx_type == "rain":
            noise = rng.normal(0, 0.4, n).astype(np.float32)
            kernel = np.ones(6, dtype=np.float32) / 6.0
            sig = np.convolve(noise, kernel, mode="same") * (0.85 + 0.15 * np.sin(2 * math.pi * 0.5 * t))
        elif sfx_type == "sci_fi_hum":
            sig = (
                0.5 * np.sin(2 * math.pi * 82.0 * t)
                + 0.3 * np.sin(2 * math.pi * 164.5 * t)
                + 0.2 * np.sin(2 * math.pi * 246.0 * t)
            ) * (0.7 + 0.3 * np.sin(2 * math.pi * 2.2 * t))
        elif sfx_type == "chime":
            sig = (
                np.sin(2 * math.pi * 880 * t)
                + 0.6 * np.sin(2 * math.pi * 1318.5 * t)
                + 0.4 * np.sin(2 * math.pi * 1760 * t)
            ) * np.exp(-t * 3.2)
        elif sfx_type == "powerup":
            freq = 260.0 + 950.0 * (t / max(duration_s, 0.1)) ** 1.5
            sig = np.sin(2 * math.pi * np.cumsum(freq) / SR) * np.minimum(t / 0.05, 1.0) * np.exp(-t * 1.1)
        elif sfx_type == "wind":
            noise = rng.normal(0, 0.5, n).astype(np.float32)
            kernel = np.ones(40, dtype=np.float32) / 40.0
            sig = np.convolve(noise, kernel, mode="same") * (0.5 + 0.5 * np.sin(2 * math.pi * 0.4 * t))
        else:  # ui_click
            sig = np.sin(2 * math.pi * 1400 * t) * np.exp(-t * 48.0)

        out_path = self.assets.new_path("audio", "wav", prefix=f"sfx_{sfx_type}")
        _write_stereo_wav(out_path, sig, sig * 0.96, SR)
        asset = self.assets.register(
            kind="audio",
            path=out_path,
            title=f"SFX: {sfx_type}",
            prompt=sfx_type,
            meta={
                "subtype": "sfx",
                "sfx_type": sfx_type,
                "duration_s": duration_s,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
        )
        return {"ok": True, "asset": asset}

    def generate_tts(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Offline Windows SAPI draft Text-to-Speech (use Voice Studio for expressive neural TTS)."""
        t0 = time.perf_counter()
        text = (params.get("text") or "Welcome to Nexus Code Studio.").strip()
        rate = max(-5, min(5, int(params.get("rate", 0))))
        out_path = self.assets.new_path("audio", "wav", prefix="tts")
        used_sapi = False

        if os.name == "nt":
            safe_txt = text.replace("'", "''")
            ps_cmd = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.Rate = {rate}; "
                f"$s.SetOutputToWaveFile('{str(out_path)}'); "
                f"$s.Speak('{safe_txt}'); "
                "$s.Dispose();"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                timeout=20,
            )
            used_sapi = proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 100

        if not used_sapi:
            dur = min(6.0, max(1.0, len(text) * 0.06))
            n = int(SR * dur)
            t = np.arange(n, dtype=np.float32) / SR
            sig = np.sin(2 * math.pi * (220 + 60 * np.sin(2 * math.pi * 3.0 * t)) * t) * 0.35
            _write_stereo_wav(out_path, sig, sig, SR)

        asset = self.assets.register(
            kind="audio",
            path=out_path,
            title=f"Voice: {text[:36]}",
            prompt=text,
            meta={
                "subtype": "tts",
                "engine": "windows-sapi" if used_sapi else "synth-fallback",
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
        )
        return {"ok": True, "asset": asset}

    def process_audio(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """WAV DSP Editor: trim, gain, speed/pitch, C^1 raised-cosine fade, reverse, lowpass."""
        asset_id = params.get("asset_id") or ""
        src = self.assets.resolve_path(asset_id)
        if not src:
            raise FileNotFoundError("Audio asset not found")

        left, right, sr = _read_wav(src)
        dur = len(left) / sr
        start_s = max(0.0, float(params.get("start_s", 0.0)))
        end_s = min(dur, float(params.get("end_s", dur) or dur))
        if end_s > start_s:
            left = left[int(start_s * sr):int(end_s * sr)]
            right = right[int(start_s * sr):int(end_s * sr)]

        speed = max(0.5, min(2.0, float(params.get("speed", 1.0))))
        if abs(speed - 1.0) > 1e-3 and len(left) > 16:
            new_n = max(16, int(len(left) / speed))
            xp = np.linspace(0, 1, len(left))
            xnew = np.linspace(0, 1, new_n)
            left = np.interp(xnew, xp, left).astype(np.float32)
            right = np.interp(xnew, xp, right).astype(np.float32)

        if params.get("reverse"):
            left = left[::-1].copy()
            right = right[::-1].copy()

        if params.get("lowpass"):
            k = np.ones(12, dtype=np.float32) / 12.0
            left = np.convolve(left, k, mode="same")
            right = np.convolve(right, k, mode="same")

        gain_db = float(params.get("gain_db", 0.0))
        if abs(gain_db) > 0.01:
            g = 10.0 ** (gain_db / 20.0)
            left = left * g
            right = right * g

        fade_s = max(0.0, float(params.get("fade_s", 0.0)))
        if fade_s > 0 and len(left) > 32:
            fn = min(int(fade_s * sr), len(left) // 3)
            u = np.linspace(0.0, 1.0, fn, dtype=np.float32)
            ramp = 0.5 * (1.0 - np.cos(np.pi * u))
            left[:fn] *= ramp
            right[:fn] *= ramp
            left[-fn:] *= ramp[::-1]
            right[-fn:] *= ramp[::-1]

        out_path = self.assets.new_path("audio", "wav", prefix="edit")
        _write_stereo_wav(out_path, left, right, sr)
        asset = self.assets.register(
            kind="audio",
            path=out_path,
            title=f"Edited {src.stem}",
            parent_ids=[asset_id],
            meta={
                "subtype": "edit",
                "source_id": asset_id,
                "duration_s": round(len(left) / sr, 2),
                "sample_rate": sr,
            },
        )
        return {"ok": True, "asset": asset}

    def mix_tracks(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Mix two audio assets in parallel with independent gain and equal-power raised-cosine loop crossfade."""
        id_a = params.get("asset_a_id") or ""
        id_b = params.get("asset_b_id") or ""
        pa = self.assets.resolve_path(id_a)
        pb = self.assets.resolve_path(id_b)
        if not pa or not pb:
            raise FileNotFoundError("Select both Track A and Track B to mix")

        la, ra, sra = _read_wav(pa)
        lb, rb, srb = _read_wav(pb)
        if srb != sra and len(lb) > 8:
            lb = _resample_linear_or_poly(lb, srb, sra)
            rb = _resample_linear_or_poly(rb, srb, sra)

        n = max(len(la), len(lb))
        ga = 10.0 ** (float(params.get("gain_a_db", 0.0)) / 20.0)
        gb = 10.0 ** (float(params.get("gain_b_db", -6.0)) / 20.0)
        out_l = np.zeros(n, dtype=np.float32)
        out_r = np.zeros(n, dtype=np.float32)
        out_l[:len(la)] += la * ga
        out_r[:len(ra)] += ra * ga
        out_l[:len(lb)] += lb * gb
        out_r[:len(rb)] += rb * gb

        loop_xfade = max(0.0, min(2.0, float(params.get("loop_crossfade_s", 0.0))))
        if loop_xfade > 0.02 and n > int(loop_xfade * sra * 3):
            xf = int(loop_xfade * sra)
            u = np.linspace(0.0, 1.0, xf, dtype=np.float32)
            g_in = np.sin(0.5 * np.pi * u).astype(np.float32)
            g_out = np.cos(0.5 * np.pi * u).astype(np.float32)
            out_l[:xf] = out_l[:xf] * g_in + out_l[-xf:] * g_out
            out_r[:xf] = out_r[:xf] * g_in + out_r[-xf:] * g_out
            out_l = out_l[:-xf]
            out_r = out_r[:-xf]

        out_path = self.assets.new_path("audio", "wav", prefix="mix")
        _write_stereo_wav(out_path, out_l, out_r, sra)
        asset = self.assets.register(
            "audio", out_path, title=f"Mix: {pa.stem[:14]} + {pb.stem[:14]}",
            parent_ids=[id_a, id_b],
            meta={
                "subtype": "mix",
                "loop_crossfade_s": loop_xfade,
                "crossfade_curve": "equal_power_cosine",
                "duration_s": round(len(out_l) / sra, 2),
                "sample_rate": sra,
            },
        )
        return {"ok": True, "asset": asset}

    def stitch_tracks(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Sequentially stitch 2+ audio tracks with natural equal-power raised-cosine transitions."""
        ids: List[str] = list(params.get("asset_ids") or [])
        if not ids:
            a_id = params.get("asset_a_id") or ""
            b_id = params.get("asset_b_id") or ""
            if a_id and b_id:
                ids = [a_id, b_id]
        if len(ids) < 2:
            raise ValueError("Provide at least two audio assets to stitch sequentially")

        xfade_s = max(0.0, min(4.0, float(params.get("crossfade_s", 0.35))))
        target_sr = SR
        stitched_l = np.zeros(0, dtype=np.float32)
        stitched_r = np.zeros(0, dtype=np.float32)
        titles: List[str] = []

        for idx, aid in enumerate(ids):
            p = self.assets.resolve_path(aid)
            if not p:
                raise FileNotFoundError(f"Audio asset not found: {aid}")
            l_ch, r_ch, sr = _read_wav(p)
            if idx == 0:
                target_sr = sr
                stitched_l, stitched_r = l_ch, r_ch
            else:
                if sr != target_sr:
                    l_ch = _resample_linear_or_poly(l_ch, sr, target_sr)
                    r_ch = _resample_linear_or_poly(r_ch, sr, target_sr)
                xf_n = int(xfade_s * target_sr)
                stitched_l = equal_power_crossfade(stitched_l, l_ch, xf_n)
                stitched_r = equal_power_crossfade(stitched_r, r_ch, xf_n)
            titles.append(p.stem[:12])

        out_path = self.assets.new_path("audio", "wav", prefix="stitch")
        _write_stereo_wav(out_path, stitched_l, stitched_r, target_sr)
        asset = self.assets.register(
            "audio",
            out_path,
            title=f"Stitch: {' -> '.join(titles[:3])}",
            parent_ids=ids,
            meta={
                "subtype": "stitch",
                "crossfade_s": xfade_s,
                "crossfade_curve": "equal_power_cosine",
                "segments": len(ids),
                "duration_s": round(len(stitched_l) / target_sr, 2),
                "sample_rate": target_sr,
            },
        )
        return {"ok": True, "asset": asset}

    def generate_modal(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Physics R&D v2: Vectorized Physical Modal Synthesizer (plucked string + resonant drum membrane)."""
        t0 = time.perf_counter()
        duration_s = max(0.5, min(15.0, float(params.get("duration_s", 3.0))))
        n_modes = max(4, min(32, int(params.get("modes", 16))))
        string_len = max(0.2, min(2.0, float(params.get("string_L_m", 0.65))))
        tension = max(20.0, min(300.0, float(params.get("string_T_N", 80.0))))
        mu = max(0.001, min(0.02, float(params.get("string_mu", 0.004))))

        n = int(SR * duration_s)
        t = np.arange(n, dtype=np.float32) / SR

        f0 = math.sqrt(tension / mu) / (2.0 * string_len)
        ks = np.arange(1, n_modes + 1, dtype=np.float32)[:, None]
        freqs_s = f0 * ks
        amps_s = (1.0 / (ks ** 1.35)) * np.sin(math.pi * ks * 0.23)
        damp_s = 1.4 + 0.32 * ks
        sig_l = np.zeros(n, dtype=np.float32)
        sig_r = np.zeros(n, dtype=np.float32)
        for k_idx in range(n_modes):
            m_wave = float(amps_s[k_idx, 0]) * np.exp(-float(damp_s[k_idx, 0]) * t) * np.sin(2.0 * math.pi * float(freqs_s[k_idx, 0]) * t)
            pan = 0.5 + 0.25 * math.sin(k_idx * 0.7)
            sig_l += m_wave * (1.0 - pan * 0.35)
            sig_r += m_wave * (0.65 + pan * 0.35)

        bessel_zeros = [2.4048, 5.5201, 8.6537, 11.7915, 14.9309, 18.0711, 21.2116, 24.3525]
        c_mem = float(params.get("membrane_c", 60.0))
        r_mem = float(params.get("membrane_r", 0.15))
        for j, alpha in enumerate(bessel_zeros[: max(2, n_modes // 3)]):
            fm = (alpha * c_mem) / (2.0 * math.pi * r_mem)
            dm = 4.5 + 1.1 * j
            am = 0.45 / ((j + 1) ** 1.2)
            mw = am * np.exp(-dm * t) * np.sin(2.0 * math.pi * fm * t)
            sig_l += mw
            sig_r += mw * 0.97

        out_path = self.assets.new_path("audio", "wav", prefix=f"modal_{n_modes}")
        _write_stereo_wav(out_path, sig_l, sig_r, SR)
        asset = self.assets.register(
            "audio", out_path, title=f"Modal Physics ({n_modes} modes · {f0:.1f}Hz)",
            meta={
                "subtype": "modal_physics", "modes": n_modes, "fundamental_hz": round(f0, 2),
                "duration_s": duration_s, "sample_rate": SR, "elapsed_s": round(time.perf_counter() - t0, 2),
            },
        )
        return {"ok": True, "asset": asset}
