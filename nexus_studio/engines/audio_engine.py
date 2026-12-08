"""Audio & Music Studio Engine — Procedural Music Synth, SFX, Offline TTS & WAV DSP Editor."""

from __future__ import annotations

import hashlib
import math
import os
import subprocess
import time
import wave
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from ..config import StudioConfig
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


def _write_stereo_wav(path: Path, left: np.ndarray, right: np.ndarray, sr: int = SR) -> None:
    peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-6)
    scale = min(0.92 / peak, 1.0)
    l16 = np.clip(left * scale * 32767.0, -32768, 32767).astype(np.int16)
    r16 = np.clip(right * scale * 32767.0, -32768, 32767).astype(np.int16)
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


class AudioStudioEngine:
    """Multi-track stereo synthesizer, SFX generator, local TTS, and WAV DSP editor."""

    MOODS = ["cyberpunk", "lofi", "cinematic", "ambient", "synthwave"]
    SFX_TYPES = ["laser", "explosion", "rain", "sci_fi_hum", "chime", "ui_click", "powerup", "wind"]

    def __init__(self, cfg: StudioConfig, assets: AssetStore) -> None:
        self.cfg = cfg
        self.assets = assets

    def generate_music(self, params: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        prompt = (params.get("prompt") or "Midnight cyberpunk synthwave groove").strip()
        mood = (params.get("mood") or "cyberpunk").lower()
        key = params.get("key") or "Am"
        bpm = max(60, min(170, int(params.get("bpm", 112))))
        duration_s = max(2.0, min(30.0, float(params.get("duration_s", 8.0))))

        seed = int.from_bytes(hashlib.sha256(f"{prompt}|{mood}|{key}".encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)

        n_samples = int(SR * duration_s)
        t = np.arange(n_samples, dtype=np.float32) / SR
        scale = SCALES.get(key, SCALES["Am"])

        left = np.zeros(n_samples, dtype=np.float32)
        right = np.zeros(n_samples, dtype=np.float32)

        beat_s = 60.0 / bpm
        bar_s = beat_s * 4.0

        # 1. Warm Stereo Pad Chords (4-bar progression: i - VI - III - VII)
        prog = [0, 5, 2, 6]
        for bar_idx in range(int(math.ceil(duration_s / bar_s))):
            s0 = int(bar_idx * bar_s * SR)
            s1 = min(n_samples, int((bar_idx + 1) * bar_s * SR))
            if s0 >= s1:
                break
            lt = np.arange(s1 - s0, dtype=np.float32) / SR
            env = np.minimum(lt / 0.18, 1.0) * np.minimum(((s1 - s0) / SR - lt) / 0.25, 1.0)
            env = np.clip(env, 0.0, 1.0)
            root_idx = prog[bar_idx % len(prog)]
            chord = [scale[root_idx % 7], scale[(root_idx + 2) % 7], scale[(root_idx + 4) % 7]]
            pad_l = np.zeros_like(lt)
            pad_r = np.zeros_like(lt)
            for f in chord:
                pad_l += np.sin(2 * math.pi * f * lt) + 0.35 * np.sin(2 * math.pi * f * 1.004 * lt)
                pad_r += np.sin(2 * math.pi * f * 0.996 * lt) + 0.35 * np.sin(2 * math.pi * f * 2.0 * lt)
            gain = 0.16 if mood != "ambient" else 0.24
            left[s0:s1] += pad_l * env * gain
            right[s0:s1] += pad_r * env * gain

            # Sub bass on root
            bass_f = chord[0] * 0.5
            bass = np.sin(2 * math.pi * bass_f * lt) * (0.28 if mood != "ambient" else 0.16)
            left[s0:s1] += bass * env
            right[s0:s1] += bass * env

        # 2. Melodic Arpeggiator (16th / 8th notes)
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
            env = np.exp(-lt * (7.5 if mood in ("cyberpunk", "synthwave") else 4.2))
            if mood in ("cyberpunk", "synthwave"):
                sig = (2.0 * ((freq * lt) % 1.0) - 1.0) * 0.5 + np.sin(2 * math.pi * freq * lt) * 0.5
            else:
                sig = np.sin(2 * math.pi * freq * lt) + 0.2 * np.sin(4 * math.pi * freq * lt)
            pan = 0.5 + 0.35 * math.sin(st * 0.9)
            left[s0:s1] += sig * env * 0.18 * (1.0 - pan * 0.5)
            right[s0:s1] += sig * env * 0.18 * (0.5 + pan * 0.5)

        # 3. Drums (Kick + Snare + Hi-Hat) except pure ambient
        if mood != "ambient":
            n_beats = int(duration_s / beat_s)
            for b in range(n_beats):
                s0 = int(b * beat_s * SR)
                # Kick on beats 0, 2 (or every beat in cyberpunk/synthwave)
                if b % 2 == 0 or mood in ("cyberpunk", "synthwave"):
                    klen = min(int(0.18 * SR), n_samples - s0)
                    if klen > 0:
                        kt = np.arange(klen, dtype=np.float32) / SR
                        kfreq = 140.0 * np.exp(-kt * 26.0) + 42.0
                        kick = np.sin(2 * math.pi * np.cumsum(kfreq) / SR) * np.exp(-kt * 16.0) * 0.48
                        left[s0:s0 + klen] += kick
                        right[s0:s0 + klen] += kick
                # Snare on beats 1, 3
                if b % 2 == 1:
                    slen = min(int(0.14 * SR), n_samples - s0)
                    if slen > 0:
                        st_arr = np.arange(slen, dtype=np.float32) / SR
                        snare = (
                            rng.normal(0, 1, slen).astype(np.float32) * 0.65
                            + np.sin(2 * math.pi * 190 * st_arr) * 0.35
                        ) * np.exp(-st_arr * 22.0) * 0.25
                        left[s0:s0 + slen] += snare
                        right[s0:s0 + slen] += snare
                # Off-beat hi-hat
                h0 = int((b + 0.5) * beat_s * SR)
                hlen = min(int(0.045 * SR), n_samples - h0)
                if hlen > 0 and h0 < n_samples:
                    ht = np.arange(hlen, dtype=np.float32) / SR
                    hat = rng.normal(0, 1, hlen).astype(np.float32) * np.exp(-ht * 65.0) * 0.11
                    left[h0:h0 + hlen] += hat * 0.85
                    right[h0:h0 + hlen] += hat * 1.15

        # 4. Subtle stereo ping-pong echo + smooth fade out
        delay_n = int(beat_s * 0.75 * SR)
        if delay_n < n_samples:
            left[delay_n:] += right[:-delay_n] * 0.24
            right[delay_n:] += left[:-delay_n] * 0.22
        fade_n = min(int(0.35 * SR), n_samples // 4)
        fade = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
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
            # Simple lowpass via cumulative moving average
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
        """Offline Windows SAPI Text-to-Speech (100% free, zero API keys) with synth fallback."""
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
            # Melodic formant preview fallback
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
        """WAV DSP Editor: trim, gain, speed/pitch, fade, reverse, lowpass."""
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
            ramp = np.linspace(0.0, 1.0, fn, dtype=np.float32)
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
            meta={
                "subtype": "edit",
                "source_id": asset_id,
                "duration_s": round(len(left) / sr, 2),
                "sample_rate": sr,
            },
        )
        return {"ok": True, "asset": asset}

    def mix_tracks(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Mix two audio assets (e.g. Voiceover + Music bed, or Music + SFX) with independent gain and optional seamless loop crossfade."""
        id_a = params.get("asset_a_id") or ""
        id_b = params.get("asset_b_id") or ""
        pa = self.assets.resolve_path(id_a)
        pb = self.assets.resolve_path(id_b)
        if not pa or not pb:
            raise FileNotFoundError("Select both Track A and Track B to mix")

        la, ra, sra = _read_wav(pa)
        lb, rb, srb = _read_wav(pb)
        if srb != sra and len(lb) > 8:
            new_n = int(len(lb) * sra / srb)
            xp = np.linspace(0, 1, len(lb))
            xn = np.linspace(0, 1, new_n)
            lb = np.interp(xn, xp, lb).astype(np.float32)
            rb = np.interp(xn, xp, rb).astype(np.float32)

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
            ramp = np.linspace(0.0, 1.0, xf, dtype=np.float32)
            out_l[:xf] = out_l[:xf] * ramp + out_l[-xf:] * (1.0 - ramp)
            out_r[:xf] = out_r[:xf] * ramp + out_r[-xf:] * (1.0 - ramp)
            out_l = out_l[:-xf]
            out_r = out_r[:-xf]

        out_path = self.assets.new_path("audio", "wav", prefix="mix")
        _write_stereo_wav(out_path, out_l, out_r, sra)
        asset = self.assets.register(
            "audio", out_path, title=f"Mix: {pa.stem[:14]} + {pb.stem[:14]}",
            parent_ids=[id_a, id_b],
            meta={"subtype": "mix", "duration_s": round(len(out_l) / sra, 2), "sample_rate": sra},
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

        # 1. Plucked string harmonic modes: f_k = (k / 2L) * sqrt(T / mu)
        f0 = math.sqrt(tension / mu) / (2.0 * string_len)
        ks = np.arange(1, n_modes + 1, dtype=np.float32)[:, None]
        freqs_s = f0 * ks
        amps_s = (1.0 / (ks ** 1.35)) * np.sin(math.pi * ks * 0.23)  # pluck at 23% length
        damp_s = 1.4 + 0.32 * ks
        # Vectorized modal sum in chunks to keep RAM tiny
        sig_l = np.zeros(n, dtype=np.float32)
        sig_r = np.zeros(n, dtype=np.float32)
        for k_idx in range(n_modes):
            m_wave = float(amps_s[k_idx, 0]) * np.exp(-float(damp_s[k_idx, 0]) * t) * np.sin(2.0 * math.pi * float(freqs_s[k_idx, 0]) * t)
            pan = 0.5 + 0.25 * math.sin(k_idx * 0.7)
            sig_l += m_wave * (1.0 - pan * 0.35)
            sig_r += m_wave * (0.65 + pan * 0.35)

        # 2. Axisymmetric drum membrane Bessel zeros J_0(alpha_m) = 0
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
