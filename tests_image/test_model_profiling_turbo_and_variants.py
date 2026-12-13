"""30 tests for G:\\mdels profiling, native safetensors/TorchScript loading, FlowMatch Turbo speed, quality boost & micro-delta frames."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import time
import unittest

import numpy as np
from PIL import Image

from nexus_simple import NexusMemory
from nexus_simple.media.math_core import TensorCanvas

from nexus_image import (
    MicroExpertRegistry,
    NexusImageExtension,
    RigLibrary,
    SpectralTexturePrior,
    apply_detail_micro_enhance_np,
    attach_nexus_image,
    generate_micro_delta_series,
    generate_variant_frame,
    profile_nexus_image,
    read_safetensors_header,
    read_safetensors_tensor,
    render_frame_pro,
    sample_cascaded_diffusion,
    scan_model_zoo,
)
from nexus_image.generative_diffusion import _flow_match_shifted_sigma
from nexus_image.model_profiler import ModelZooProfile
from nexus_image.safetensors_io import extract_safetensors_projection_tensors, load_torch_or_bin_state_dict


MODELS_ROOT = Path(r"G:\mdels")


def _write_synthetic_safetensors(path: Path, tensors: dict[str, np.ndarray], *, bf16: bool = False, metadata: dict[str, str] | None = None) -> None:
    hdr: dict[str, object] = {}
    if metadata:
        hdr["__metadata__"] = metadata
    chunks: list[bytes] = []
    cursor = 0
    for name, arr in tensors.items():
        if bf16:
            f32 = np.ascontiguousarray(arr, dtype=np.float32)
            u32 = f32.view(np.uint32)
            raw = (u32 >> 16).astype(np.uint16).tobytes()
            dt = "BF16"
        else:
            f32 = np.ascontiguousarray(arr, dtype=np.float32)
            raw = f32.tobytes()
            dt = "F32"
        hdr[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [cursor, cursor + len(raw)]}
        chunks.append(raw)
        cursor += len(raw)
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)


class TestNativeSafetensorsAndCheckpoints(unittest.TestCase):
    def test_01_read_synthetic_f32_and_bf16_safetensors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_f32 = Path(td) / "f32.safetensors"
            p_bf16 = Path(td) / "bf16.safetensors"
            arr = np.array([[1.25, -0.5], [3.5, 0.75]], dtype=np.float32)
            _write_synthetic_safetensors(p_f32, {"w": arr}, bf16=False, metadata={"ver": "1"})
            _write_synthetic_safetensors(p_bf16, {"w": arr}, bf16=True)

            _, hdr, meta = read_safetensors_header(p_f32)
            self.assertEqual(meta["ver"], "1")
            self.assertEqual(hdr["w"]["shape"], [2, 2])
            np.testing.assert_allclose(read_safetensors_tensor(p_f32, "w"), arr, atol=1e-6)
            np.testing.assert_allclose(read_safetensors_tensor(p_bf16, "w"), arr, atol=2e-2)

    def test_02_extract_lora_ab_pair_projection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lora.safetensors"
            a = np.ones((4, 16), dtype=np.float32) * 0.1
            b = np.ones((16, 4), dtype=np.float32) * 0.2
            _write_synthetic_safetensors(
                p,
                {"block0.attn.lora_A.weight": a, "block0.attn.lora_B.weight": b},
                bf16=True,
            )
            extracted, stats = extract_safetensors_projection_tensors(p)
            self.assertEqual(stats["lora_pairs"], 1)
            self.assertTrue(any(k.startswith("lora_delta:") for k in extracted))

    def test_03_registry_loads_synthetic_safetensors_expert(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sky_expert.safetensors"
            _write_synthetic_safetensors(p, {"conv.weight": np.ones((16, 7, 3, 3), dtype=np.float32) * 0.05}, bf16=True)
            reg = MicroExpertRegistry(weights_dir=td)
            exp = reg.get_expert("sky")
            self.assertEqual(exp.source, "file:sky_expert.safetensors")

    def test_04_invalid_safetensors_header_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.safetensors"
            bad.write_bytes(b"\x01\x02")
            with self.assertRaises(ValueError):
                read_safetensors_header(bad)

    @unittest.skipUnless(MODELS_ROOT.exists(), "G:\\mdels not present")
    def test_05_real_g_mdels_scan_model_zoo(self) -> None:
        inv = scan_model_zoo(MODELS_ROOT)
        self.assertTrue(inv["exists"])
        self.assertEqual(inv["scheduler"].get("shift"), 3.0)
        self.assertEqual(inv["vae"].get("latent_channels"), 16)
        self.assertGreaterEqual(len(inv["loras"]), 10)
        self.assertGreaterEqual(len(inv["ic_loras"]), 4)
        self.assertGreaterEqual(len(inv["showcases"]), 4)

    @unittest.skipUnless((MODELS_ROOT / "Z-Image-Turbo" / "vae" / "diffusion_pytorch_model.safetensors").is_file(), "Z-Image-Turbo VAE missing")
    def test_06_real_z_image_vae_selective_conv_extract(self) -> None:
        vae_p = MODELS_ROOT / "Z-Image-Turbo" / "vae" / "diffusion_pytorch_model.safetensors"
        t0 = time.perf_counter()
        ext, stats = extract_safetensors_projection_tensors(vae_p, max_pairs=2)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertGreater(stats["conv4d_candidates"], 10)
        self.assertGreater(len(ext), 0)
        self.assertLess(elapsed_ms, 1500.0)

    @unittest.skipUnless((MODELS_ROOT / "loras" / "cinematic-cyberpunk-style" / "Cinematic_sci-fi-cyberpunk.safetensors").is_file(), "Cyberpunk LoRA missing")
    def test_07_real_cyberpunk_lora_binds_to_micro_expert(self) -> None:
        lora_p = MODELS_ROOT / "loras" / "cinematic-cyberpunk-style" / "Cinematic_sci-fi-cyberpunk.safetensors"
        reg = MicroExpertRegistry()
        reg.register_external("architecture", lora_p, strength=0.72)
        exp = reg.get_expert("architecture")
        self.assertEqual(exp.source, "file:Cinematic_sci-fi-cyberpunk.safetensors")

    @unittest.skipUnless((MODELS_ROOT / "ic-loras" / "upscale" / "ltx2.3_upscale_ic-lora_06250.safetensors").is_file(), "Upscale IC-LoRA missing")
    def test_08_real_upscale_ic_lora_binds_and_runs_roi(self) -> None:
        up_p = MODELS_ROOT / "ic-loras" / "upscale" / "ltx2.3_upscale_ic-lora_06250.safetensors"
        reg = MicroExpertRegistry()
        reg.register_external("water", up_p, strength=0.65)
        exp = reg.get_expert("water")
        rgb = np.full((32, 32, 3), 0.5, dtype=np.float32)
        mask = np.ones((32, 32), dtype=np.float32)
        out = exp.apply_to_region(rgb, region_mask=mask)
        self.assertEqual(out.shape, (32, 32, 3))

    @unittest.skipUnless((MODELS_ROOT / "dpt-hybrid-midas" / "pytorch_model.bin").is_file(), "MiDaS bin missing")
    def test_09_real_midas_bin_header_weights_load_cleanly(self) -> None:
        sd = load_torch_or_bin_state_dict(MODELS_ROOT / "dpt-hybrid-midas" / "pytorch_model.bin", max_tensors=4)
        self.assertGreater(len(sd), 0)

    @unittest.skipUnless((MODELS_ROOT / "dw-ll_ucoco_384_bs5.torchscript.pt").is_file(), "TorchScript pt missing")
    def test_10_real_torchscript_pt_loads_weights(self) -> None:
        sd = load_torch_or_bin_state_dict(MODELS_ROOT / "dw-ll_ucoco_384_bs5.torchscript.pt", max_tensors=4)
        self.assertGreater(len(sd), 0)

    @unittest.skipUnless(MODELS_ROOT.exists(), "G:\\mdels not present")
    def test_11_profile_nexus_image_with_g_mdels_and_nexus_memory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with NexusMemory(save_dir=td, use_bpcn=False, embed_provider="hash_offline") as mem:
                prof = profile_nexus_image(MODELS_ROOT, memory=mem, fit_showcases=True)
                self.assertEqual(prof.flow_shift, 3.0)
                self.assertEqual(prof.turbo_steps, 4)
                self.assertAlmostEqual(prof.vae_scaling_factor, 0.3611, places=3)
                self.assertEqual(prof.depth_model_arch, "DPTForDepthEstimation")
                self.assertIn("photoreal", prof.spectral_priors)
                self.assertGreaterEqual(len(prof.expert_bindings), 4)
                fact = mem.ctrl.svyaz.store.get("nexus_image_profile", "active", namespace=mem.ctrl.config.namespace)
                self.assertIsNotNone(fact)
                restored = ModelZooProfile.from_json(fact.value)
                self.assertEqual(restored.flow_shift, 3.0)

    def test_12_model_zoo_profile_recommended_spec_patch(self) -> None:
        prof = ModelZooProfile(models_root="dummy", flow_shift=3.0, turbo_steps=4, vae_scaling_factor=0.3611)
        patch = prof.recommended_spec_patch(style="cyber_neon")
        self.assertEqual(patch["speed_profile"], "turbo")
        self.assertEqual(patch["diffusion"]["sampler"], "flow_turbo")
        self.assertEqual(patch["style"], "cyber_neon")


class TestTurboSpeedAndQualityBoost(unittest.TestCase):
    def test_13_flow_match_shifted_sigma_monotone_and_shifted(self) -> None:
        # With shift=3.0, sigma(0.5) = 1.5 / 2.0 = 0.75 (> 0.5)
        self.assertAlmostEqual(_flow_match_shifted_sigma(0.5, shift=3.0), 0.75, places=4)
        self.assertLess(_flow_match_shifted_sigma(0.1, shift=3.0), _flow_match_shifted_sigma(0.9, shift=3.0))

    def test_14_detail_micro_enhance_boosts_edge_contrast_in_bounds(self) -> None:
        yy, xx = np.mgrid[0:32, 0:32].astype(np.float32)
        base = np.repeat((0.5 + 0.15 * np.sin(xx * 0.45))[..., None], 3, axis=-1).astype(np.float32)
        sharp = apply_detail_micro_enhance_np(base, strength=0.6)
        grad_before = float(np.mean(np.abs(np.diff(base, axis=1))))
        grad_after = float(np.mean(np.abs(np.diff(sharp, axis=1))))
        self.assertGreater(grad_after, grad_before)
        self.assertGreaterEqual(float(sharp.min()), 0.0)
        self.assertLessEqual(float(sharp.max()), 1.0)

    def test_15_flow_turbo_diffusion_faster_than_heun_16_steps(self) -> None:
        can1 = TensorCanvas(96, 96)
        can1._arr[..., :3] = 0.45
        can2 = TensorCanvas(96, 96)
        can2._arr[..., :3] = 0.45

        t0 = time.perf_counter()
        _, meta_slow = sample_cascaded_diffusion(can1, steps=16, sampler="heun", speed_profile="balanced", seed=42)
        t_slow = time.perf_counter() - t0

        t1 = time.perf_counter()
        _, meta_fast = sample_cascaded_diffusion(can2, steps=4, sampler="flow_turbo", speed_profile="turbo", detail_boost=0.25, seed=42)
        t_fast = time.perf_counter() - t1

        self.assertEqual(meta_fast["sampler"], "flow_turbo")
        self.assertEqual(meta_fast["speed_profile"], "turbo")
        self.assertLess(meta_fast["steps_executed"], meta_slow["steps_executed"])
        self.assertLess(t_fast, t_slow)

    def test_16_render_frame_pro_turbo_mode_reports_wall_ms_and_flow_turbo(self) -> None:
        spec = RigLibrary.instantiate("cat_sitting", width=96, height=96)
        spec["speed_profile"] = "turbo"
        spec["detail_boost"] = 0.28
        can, _, _, depth, rep, meta = render_frame_pro(spec)
        self.assertEqual(meta["speed_profile"], "turbo")
        self.assertEqual(meta["sampler"], "flow_turbo")
        self.assertGreater(meta["wall_ms"], 0.0)
        self.assertIsNotNone(depth)
        self.assertGreaterEqual(rep.score, 0.7)
        self.assertTrue(np.all(np.isfinite(can._arr)))

    @unittest.skipUnless((MODELS_ROOT / "Z-Image-Turbo" / "assets" / "showcase_realistic.png").is_file(), "showcase_realistic missing")
    def test_17_fit_spectral_prior_from_real_showcase_and_render_with_it(self) -> None:
        with Image.open(str(MODELS_ROOT / "Z-Image-Turbo" / "assets" / "showcase_realistic.png")) as im:
            thumb = np.asarray(im.convert("RGB").resize((96, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        prior = SpectralTexturePrior.fit_from_image(thumb, kind="z_turbo_photo")
        spec = RigLibrary.instantiate("owl_perched", width=64, height=64)
        spec["speed_profile"] = "turbo"
        can, _, _, _, _, meta = render_frame_pro(spec, spectral_prior=prior)
        self.assertEqual(meta["spectral_prior"], "z_turbo_photo")
        self.assertTrue(np.all(np.isfinite(can._arr)))


class TestSingleMicroDeltaVariantFrames(unittest.TestCase):
    def _base_cat_spec(self, size: int = 64) -> tuple[dict, np.ndarray]:
        spec = RigLibrary.instantiate("cat_sitting", width=size, height=size, params={"collar": True, "collar_color": "#dc2626"})
        spec["speed_profile"] = "turbo"
        can, _, _, _, _, _ = render_frame_pro(spec)
        return spec, can._arr[..., :3].astype(np.float32)

    def test_18_variant_frame_parametric_collar_change_locks_rest(self) -> None:
        spec, base_rgb = self._base_cat_spec(64)
        res = generate_variant_frame(
            spec,
            base_rgb=base_rgb,
            layer_deltas={"collar_band": {"fill": "#2563eb"}},
            speed_profile="turbo",
        )
        self.assertEqual(res["kind"], "variant_frame")
        self.assertEqual(res["mode"], "parametric_delta")
        self.assertEqual(res["max_outside_diff"], 0.0)
        self.assertGreater(res["preserved_ratio"], 0.5)
        self.assertGreater(float(np.abs(res["rgb"] - base_rgb).max()), 0.05)

    def test_19_variant_frame_parametric_head_tilt_updates_roi_only(self) -> None:
        spec, base_rgb = self._base_cat_spec(64)
        res = generate_variant_frame(
            spec,
            base_rgb=base_rgb,
            layer_deltas={"head": {"transform": {"rotate_deg": 12.0}}},
            bbox=(0.15, 0.10, 0.85, 0.58),
            speed_profile="turbo",
        )
        self.assertEqual(res["max_outside_diff"], 0.0)
        # Bottom floor outside bbox strictly identical
        np.testing.assert_array_equal(res["rgb"][45:, :], base_rgb[45:, :])

    def test_20_variant_frame_image_roi_locks_outside_byte_for_byte(self) -> None:
        img = np.full((64, 64, 3), 0.35, dtype=np.float32)
        res = generate_variant_frame(
            img,
            prompt="glowing lantern",
            bbox=(0.60, 0.25, 0.95, 0.85),
            speed_profile="turbo",
            detail_boost=0.3,
        )
        self.assertEqual(res["mode"], "image_roi_delta")
        self.assertEqual(res["max_outside_diff"], 0.0)
        np.testing.assert_array_equal(res["rgb"][:, :32], img[:, :32])

    def test_21_variant_frame_change_strength_zero_is_exact_identity(self) -> None:
        img = np.linspace(0.1, 0.9, 48 * 48 * 3, dtype=np.float32).reshape(48, 48, 3)
        res = generate_variant_frame(
            img,
            prompt="crystal prism",
            bbox=(0.2, 0.2, 0.8, 0.8),
            change_strength=0.0,
            detail_boost=0.0,
        )
        np.testing.assert_allclose(res["rgb"], img, atol=1e-6)

    def test_22_variant_frame_saves_png_to_disk(self) -> None:
        img = np.full((48, 48, 3), 0.4, dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "v1.png"
            res = generate_variant_frame(img, bbox=(0.25, 0.25, 0.75, 0.75), prompt="moon", output_path=p)
            self.assertTrue(Path(res["image_path"]).is_file())
            self.assertIsNone(res["rgb"])

    def test_23_generate_micro_delta_series_produces_consistent_sequence(self) -> None:
        spec, _ = self._base_cat_spec(48)
        with tempfile.TemporaryDirectory() as td:
            with NexusMemory(save_dir=td, use_bpcn=False, embed_provider="hash_offline") as mem:
                series = generate_micro_delta_series(
                    spec,
                    [
                        {"layer_deltas": {"collar_band": {"fill": "#2563eb"}}},
                        {"layer_deltas": {"collar_band": {"fill": "#16a34a"}}},
                        {"layer_deltas": {"collar_band": {"fill": "#eab308"}}},
                    ],
                    output_dir=td,
                    stem_prefix="cat_var",
                    memory=mem,
                )
                self.assertEqual(len(series), 3)
                for item in series:
                    self.assertEqual(item["max_outside_diff"], 0.0)
                    self.assertTrue(Path(item["image_path"]).is_file())

    @unittest.skipUnless((MODELS_ROOT / "Z-Image-Turbo" / "assets" / "showcase_editing.png").is_file(), "showcase_editing missing")
    def test_24_real_showcase_editing_variant_frame_locks_untouched_scene(self) -> None:
        with Image.open(str(MODELS_ROOT / "Z-Image-Turbo" / "assets" / "showcase_editing.png")) as im:
            base_arr = np.asarray(im.convert("RGB").resize((128, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        reg = MicroExpertRegistry()
        reg.configure_from_model_dir(MODELS_ROOT)
        res = generate_variant_frame(
            base_arr,
            prompt="glowing lantern",
            bbox=(0.65, 0.25, 0.95, 0.90),
            style="photoreal_film",
            speed_profile="turbo",
            detail_boost=0.25,
            expert_registry=reg,
        )
        self.assertEqual(res["max_outside_diff"], 0.0)
        np.testing.assert_array_equal(res["rgb"][:, :75], base_arr[:, :75])

    def test_25_extension_profile_models_and_variant_frame_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with NexusMemory(save_dir=td, use_bpcn=False, embed_provider="hash_offline") as mem:
                ext = attach_nexus_image(mem)
                if MODELS_ROOT.exists():
                    prof = ext.profile_models(MODELS_ROOT, fit_showcases=False)
                    self.assertEqual(prof.flow_shift, 3.0)
                base_res = ext.generate_image("cat with red collar", output_dir=td, stem="base_cat", width=64, height=64, use_llm=False)
                var_res = ext.variant_frame(
                    base_res["image_path"],
                    bbox=(0.3, 0.5, 0.7, 0.8),
                    prompt="crystal",
                    output_dir=td,
                    stem="var_cat",
                )
                self.assertEqual(var_res["max_outside_diff"], 0.0)
                self.assertTrue(Path(var_res["image_path"]).is_file())

    def test_26_extension_tools_includes_variant_frame_tool(self) -> None:
        ext = NexusImageExtension()
        names = {t.name for t in ext.tools()}
        self.assertIn("nexus_image_variant_frame", names)

    def test_27_extension_variant_frame_without_anchor_raises_value_error(self) -> None:
        ext = NexusImageExtension()
        with self.assertRaises(ValueError):
            ext.variant_frame(None, prompt="moon")

    def test_28_scan_model_zoo_missing_dir_graceful(self) -> None:
        res = scan_model_zoo(r"G:\definitely_missing_dir_xyz_999")
        self.assertFalse(res["exists"])

    def test_29_registry_configure_from_missing_dir_returns_empty(self) -> None:
        reg = MicroExpertRegistry()
        self.assertEqual(reg.configure_from_model_dir(r"G:\definitely_missing_dir_xyz_999"), {})

    def test_30_turbo_faster_full_render_than_balanced_on_128px(self) -> None:
        base_spec = RigLibrary.instantiate("cat_sitting", width=128, height=128)
        spec_bal = {**base_spec, "speed_profile": "balanced"}
        spec_tur = {**base_spec, "speed_profile": "turbo"}
        _, _, _, _, _, m_bal = render_frame_pro(spec_bal)
        _, _, _, _, _, m_tur = render_frame_pro(spec_tur)
        self.assertLess(m_tur["steps_executed"], m_bal["steps_executed"])
        self.assertLess(m_tur["wall_ms"], m_bal["wall_ms"])


if __name__ == "__main__":
    unittest.main()
