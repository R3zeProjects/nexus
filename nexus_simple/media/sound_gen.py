"""Two-stage procedural Sound Generator: Silence Canvas -> Acoustic Contour Dataset -> DSP Physics Executor."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

from .math_core import TensorCanvas, clamp, encode_png, encode_wav_pcm16

_NOTE_OFFSETS = {"C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11}


def note_to_hz(note_or_hz: Any) -> float:
    """Convert scientific pitch notation (`A4`, `C#5`) or numeric Hz into frequency in Hz."""
    if isinstance(note_or_hz, (int, float)):
        return max(1.0, float(note_or_hz))
    txt = str(note_or_hz or "440").strip().upper()
    try:
        return max(1.0, float(txt))
    except ValueError:
        pass
    if len(txt) >= 2 and txt[-1].isdigit():
        octave = int(txt[-1])
        name = txt[:-1]
        if name in _NOTE_OFFSETS:
            midi = (octave + 1) * 12 + _NOTE_OFFSETS[name]
            return 440.0 * (2.0 ** ((midi - 69) / 12.0))
    return 440.0


def _adsr_gain(local_t: float, total_dur: float, adsr: Sequence[float]) -> float:
    a, d, s, r = (float(adsr[0]), float(adsr[1]), clamp(float(adsr[2])), float(adsr[3])) if len(adsr) >= 4 else (0.01, 0.08, 0.7, 0.08)
    sustain_end = max(0.0, total_dur - max(0.0, r))
    if local_t < 0.0 or local_t > total_dur:
        return 0.0
    if local_t >= sustain_end:
        rel_len = max(1e-5, total_dur - sustain_end)
        base = s if sustain_end >= a + d else (local_t / max(1e-5, a) if sustain_end < a else s)
        return clamp(base * (1.0 - (local_t - sustain_end) / rel_len))
    if a > 0 and local_t < a:
        return clamp(local_t / a)
    if d > 0 and local_t < a + d:
        return clamp(1.0 - (1.0 - s) * ((local_t - a) / d))
    return s


def _lcg_noise(state: int) -> tuple[int, float]:
    nxt = (1664525 * state + 1013904223) & 0xFFFFFFFF
    return nxt, (nxt / 2147483647.5) - 1.0


def _synthesize_event_samples(ev: dict[str, Any], sr: int) -> list[float]:
    op = str(ev.get("op") or ev.get("waveform") or ev.get("type") or "sine").strip().lower()
    dur = max(0.01, float(ev.get("duration_s", 0.4)))
    n = max(1, int(round(dur * sr)))
    f0 = note_to_hz(ev.get("note") if ev.get("note") is not None else ev.get("freq_hz", 440.0))
    f1 = note_to_hz(ev.get("freq_end_hz", f0))
    gain = clamp(float(ev.get("gain", 0.5)), 0.0, 2.0)
    adsr = ev.get("adsr") or (0.015, 0.08, 0.7, 0.08)

    if op == "samples" and isinstance(ev.get("samples"), list):
        return [float(x) * gain for x in ev["samples"][:n]]

    out = [0.0] * n
    seed_state = (int(ev.get("seed", 17)) * 2654435761 + int(f0)) & 0xFFFFFFFF

    if op == "pluck":
        # Karplus-Strong physical string excitation + damping lowpass feedback loop
        delay_len = max(2, int(round(sr / max(20.0, f0))))
        ring = [0.0] * delay_len
        for i in range(delay_len):
            seed_state, rnd = _lcg_noise(seed_state)
            ring[i] = rnd
        decay = clamp(float(ev.get("decay", 0.994)), 0.90, 0.9995)
        for i in range(n):
            idx = i % delay_len
            nxt_idx = (idx + 1) % delay_len
            val = ring[idx]
            out[i] = val * gain * _adsr_gain(i / sr, dur, (0.002, 0.02, 1.0, min(0.05, dur * 0.25)))
            ring[idx] = 0.5 * (val + ring[nxt_idx]) * decay
        return out

    if op == "drum_kick":
        f_hi = float(ev.get("freq_start_hz", 150.0))
        f_lo = float(ev.get("freq_end_hz", 42.0))
        phase = 0.0
        for i in range(n):
            t = i / sr
            freq = f_lo + (f_hi - f_lo) * math.exp(-t * 22.0)
            phase += 2.0 * math.pi * freq / sr
            env = math.exp(-t * 9.0)
            out[i] = math.sin(phase) * env * gain
        return out

    if op in ("drum_snare", "drum_hihat"):
        hp_prev = 0.0
        prev_raw = 0.0
        rate = 14.0 if op == "drum_snare" else 28.0
        body_freq = float(ev.get("freq_hz", 190.0))
        for i in range(n):
            t = i / sr
            seed_state, rnd = _lcg_noise(seed_state)
            hp = 0.85 * (hp_prev + rnd - prev_raw) if op == "drum_hihat" else rnd
            hp_prev, prev_raw = hp, rnd
            body = (0.35 * math.sin(2.0 * math.pi * body_freq * t)) if op == "drum_snare" else 0.0
            out[i] = clamp((hp * 0.8 + body) * math.exp(-t * rate) * gain, -1.0, 1.0)
        return out

    if op == "noise":
        mode = str(ev.get("noise_color") or "white").lower()
        lp = 0.0
        alpha = 0.08 if mode == "brown" else (0.28 if mode == "pink" else 1.0)
        for i in range(n):
            seed_state, rnd = _lcg_noise(seed_state)
            lp = lp + alpha * (rnd - lp)
            out[i] = lp * gain * _adsr_gain(i / sr, dur, adsr)
        return out

    phase = 0.0
    mod_ratio = float(ev.get("mod_ratio", 2.0))
    mod_index = float(ev.get("mod_index", 1.8))
    partials = ev.get("partials") or [1.0, 0.45, 0.2]

    for i in range(n):
        t = i / sr
        freq = f0 + (f1 - f0) * (t / dur) if (op == "chirp" or f1 != f0) else f0
        phase += 2.0 * math.pi * freq / sr
        env = _adsr_gain(t, dur, adsr)

        if op in ("sine", "chirp"):
            val = math.sin(phase)
        elif op == "square":
            val = 1.0 if math.sin(phase) >= 0.0 else -1.0
        elif op in ("saw", "sawtooth"):
            val = 2.0 * ((phase / (2.0 * math.pi)) % 1.0) - 1.0
        elif op == "triangle":
            p = (phase / (2.0 * math.pi)) % 1.0
            val = 4.0 * p - 1.0 if p < 0.25 else (3.0 - 4.0 * p if p < 0.75 else 4.0 * p - 5.0)
        elif op == "fm":
            val = math.sin(phase + mod_index * math.sin(phase * mod_ratio))
        elif op == "additive":
            acc = 0.0
            norm = 0.0
            for k, amp_k in enumerate(partials, 1):
                a_k = float(amp_k)
                acc += a_k * math.sin(phase * k)
                norm += abs(a_k)
            val = acc / max(1e-6, norm)
        else:
            val = math.sin(phase)

        out[i] = val * gain * env
    return out


def _apply_biquad(samples: list[float], sr: int, kind: str, cutoff_hz: float, q: float = 0.707) -> list[float]:
    """Audio EQ Cookbook 2nd-order IIR biquad filter (lowpass / highpass / bandpass)."""
    w0 = 2.0 * math.pi * clamp(cutoff_hz, 20.0, sr * 0.45) / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(0.1, q))
    k = kind.lower()
    if k == "highpass":
        b0, b1, b2 = (1 + cos_w0) / 2, -(1 + cos_w0), (1 + cos_w0) / 2
    elif k == "bandpass":
        b0, b1, b2 = alpha, 0.0, -alpha
    else:  # lowpass
        b0, b1, b2 = (1 - cos_w0) / 2, 1 - cos_w0, (1 - cos_w0) / 2
    a0, a1, a2 = 1 + alpha, -2 * cos_w0, 1 - alpha
    b0 /= a0; b1 /= a0; b2 /= a0; a1 /= a0; a2 /= a0
    x1 = x2 = y1 = y2 = 0.0
    out = [0.0] * len(samples)
    for i, x0 in enumerate(samples):
        y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        out[i] = y0
        x2, x1, y2, y1 = x1, x0, y1, y0
    return out


class SoundGenerator:
    """Two-stage procedural Sound Executor: Silence Canvas -> Acoustic Contour Dataset -> DSP Physics Engine."""

    def extract_audio_contours(self, spec: dict[str, Any]) -> tuple[TensorCanvas, dict[str, Any]]:
        """Stage 1: render acoustic temporal envelope & frequency contour sheet on white canvas."""
        sr = max(8000, int(spec.get("sample_rate", 22050)))
        dur = max(0.05, float(spec.get("duration_s", 1.5)))
        channels = 2 if int(spec.get("channels", 1)) >= 2 else 1
        events = list(spec.get("events") or spec.get("tracks") or spec.get("notes") or ())

        sheet_w, sheet_h = 320, 120
        sheet = TensorCanvas(sheet_w, sheet_h, bg="#ffffff")
        # Baseline axis for silence canvas
        mid_y = sheet_h * 0.5
        sheet.draw_segment(0, mid_y, sheet_w, mid_y, color="#cbd5e1", width=1.0)

        event_contours: list[dict[str, Any]] = []
        bins = 24
        envelope_bins = [0.0] * bins

        for idx, ev in enumerate(events, 1):
            if not isinstance(ev, dict):
                continue
            start_s = max(0.0, float(ev.get("start_s", 0.0)))
            ev_dur = max(0.01, float(ev.get("duration_s", 0.4)))
            end_s = min(dur, start_s + ev_dur)
            f0 = note_to_hz(ev.get("note") if ev.get("note") is not None else ev.get("freq_hz", 440.0))
            f1 = note_to_hz(ev.get("freq_end_hz", f0))
            gain = clamp(float(ev.get("gain", 0.5)), 0.0, 1.0)
            adsr = ev.get("adsr") or [0.015, 0.08, 0.7, 0.08]
            op = str(ev.get("op") or ev.get("waveform") or ev.get("type") or "sine")

            event_contours.append({
                "id": str(ev.get("id") or f"ev_{idx}"),
                "op": op,
                "start_s": round(start_s, 4),
                "end_s": round(end_s, 4),
                "freq_hz": round(f0, 2),
                "freq_end_hz": round(f1, 2),
                "gain": round(gain, 3),
                "pan": float(ev.get("pan", 0.0)),
                "adsr": [float(x) for x in adsr[:4]],
            })

            # Plot ADSR contour curve onto visual white contour sheet & accumulate bin energy
            x0 = (start_s / dur) * sheet_w
            x1 = (end_s / dur) * sheet_w
            pts: list[list[float]] = []
            steps = 12
            for k in range(steps + 1):
                u = k / steps
                lt = u * ev_dur
                amp = gain * _adsr_gain(lt, ev_dur, adsr)
                px = x0 + u * max(1.0, x1 - x0)
                py = mid_y - amp * (sheet_h * 0.42)
                pts.append([px, py])
                b_idx = min(bins - 1, max(0, int(((start_s + lt) / dur) * bins)))
                envelope_bins[b_idx] = round(max(envelope_bins[b_idx], amp), 3)
            sheet.draw_polyline(pts, color="#0f172a", width=1.5, closed=False)

        dataset = {
            "kind": "audio_contour_dataset",
            "sample_rate": sr,
            "duration_s": dur,
            "channels": channels,
            "initial_canvas": "silence",
            "event_count": len(event_contours),
            "envelope_bins_24": envelope_bins,
            "events": event_contours,
            "effects": list(spec.get("effects") or ()),
            "spec": spec,
        }
        return sheet, dataset

    def render(self, spec: dict[str, Any], *, output_dir: str | Path, stem: str = "sound") -> dict[str, Any]:
        """Execute Stage 1 (silence + contour dataset) and Stage 2 (DSP tensor synthesis to PCM16 WAV)."""
        t0 = time.perf_counter()
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        sr = max(8000, int(spec.get("sample_rate", 22050)))
        dur = max(0.05, float(spec.get("duration_s", 1.5)))
        channels = 2 if int(spec.get("channels", 1)) >= 2 else 1
        total_frames = max(1, int(round(sr * dur)))
        events = list(spec.get("events") or spec.get("tracks") or spec.get("notes") or ())

        sheet, dataset = self.extract_audio_contours(spec)
        contour_img_path = out_dir / f"{stem}_contours.png"
        contour_json_path = out_dir / f"{stem}_contours.json"
        contour_img_path.write_bytes(encode_png(sheet.to_rgba_bytes(), sheet.width, sheet.height))
        contour_json_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")

        # Stage 2: Pure silence buffer -> synthesize every event cleanly -> apply DSP effects
        left = [0.0] * total_frames
        right = [0.0] * total_frames if channels == 2 else []
        events_rendered = 0

        for ev in events:
            if not isinstance(ev, dict):
                continue
            start_idx = max(0, int(round(float(ev.get("start_s", 0.0)) * sr)))
            ev_samples = _synthesize_event_samples(ev, sr)
            if not ev_samples:
                continue
            events_rendered += 1
            if channels == 2:
                pan = clamp(float(ev.get("pan", 0.0)), -1.0, 1.0)
                ang = (pan + 1.0) * math.pi * 0.25  # Constant-power pan law
                gl, gr = math.cos(ang), math.sin(ang)
                end_idx = min(total_frames, start_idx + len(ev_samples))
                for i in range(start_idx, end_idx):
                    s_val = ev_samples[i - start_idx]
                    left[i] += s_val * gl
                    right[i] += s_val * gr
            else:
                end_idx = min(total_frames, start_idx + len(ev_samples))
                for i in range(start_idx, end_idx):
                    left[i] += ev_samples[i - start_idx]

        def _process_channel(buf: list[float]) -> list[float]:
            cur = buf
            for eff in (spec.get("effects") or ()):
                if not isinstance(eff, dict):
                    continue
                ekind = str(eff.get("op") or eff.get("type") or "").strip().lower()
                if ekind in ("lowpass", "highpass", "bandpass", "biquad"):
                    f_kind = ekind if ekind != "biquad" else str(eff.get("filter", "lowpass"))
                    cur = _apply_biquad(cur, sr, f_kind, float(eff.get("cutoff_hz", 1800.0)), float(eff.get("q", 0.707)))
                elif ekind in ("echo", "delay"):
                    d_samp = max(1, int(round(float(eff.get("delay_ms", 180.0)) * sr / 1000.0)))
                    fb = clamp(float(eff.get("feedback", 0.35)), 0.0, 0.85)
                    mix = clamp(float(eff.get("mix", 0.3)), 0.0, 1.0)
                    delayed = list(cur)
                    for i in range(d_samp, len(delayed)):
                        delayed[i] += delayed[i - d_samp] * fb
                    cur = [cur[i] * (1.0 - mix) + delayed[i] * mix for i in range(len(cur))]
                elif ekind == "saturate":
                    drive = max(0.1, float(eff.get("drive", 2.0)))
                    norm = math.tanh(drive)
                    cur = [math.tanh(x * drive) / max(1e-6, norm) for x in cur]
            return cur

        left = _process_channel(left)
        if channels == 2:
            right = _process_channel(right)

        interleaved: list[float]
        if channels == 2:
            interleaved = [0.0] * (total_frames * 2)
            for i in range(total_frames):
                interleaved[2 * i] = left[i]
                interleaved[2 * i + 1] = right[i]
        else:
            interleaved = left

        peak = max((abs(x) for x in interleaved), default=0.0)
        target_peak = clamp(float(spec.get("normalize_peak", 0.92)), 0.05, 0.99)
        if peak > 1e-6 and (spec.get("normalize", True) or peak > 1.0):
            scale = target_peak / peak
            interleaved = [x * scale for x in interleaved]
            peak = target_peak

        rms = math.sqrt(sum(x * x for x in interleaved) / max(1, len(interleaved)))
        wav_path = out_dir / f"{stem}.wav"
        wav_path.write_bytes(encode_wav_pcm16(interleaved, sample_rate=sr, channels=channels))

        ev_summary = ", ".join(f"{e['id']}({e['op']}@{e['freq_hz']}Hz,{e['start_s']}s-{e['end_s']}s)" for e in dataset["events"][:8])
        context_record = (
            f"[AUDIO CONTOUR DATASET {stem}] sr={sr}Hz, dur={dur}s, ch={channels}, peak={peak:.2f}, rms={rms:.3f}, "
            f"events={len(dataset['events'])} | {ev_summary} | files={wav_path.name}"
        )

        return {
            "kind": "sound",
            "sample_rate": sr,
            "duration_s": dur,
            "channels": channels,
            "sample_count": total_frames,
            "events_rendered": events_rendered,
            "peak": round(peak, 4),
            "rms": round(rms, 4),
            "audio_path": str(wav_path),
            "contour_image_path": str(contour_img_path),
            "contour_dataset_path": str(contour_json_path),
            "contour_dataset": dataset,
            "context_record": context_record,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
