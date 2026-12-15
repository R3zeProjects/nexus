"""Client contract tests. No weights, CUDA, network, or native executable."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from nexus_simple import nexus_cli
from nexus_simple.native_engine import NativeConfig, NexusSession


def test_version_matches_product_metadata(capsys):
    from scripts import release_check

    project = release_check.version_from_pyproject(release_check.PYPROJECT.read_text(encoding="utf-8"))
    assert project and release_check.check_versions()[0]
    with pytest.raises(SystemExit) as exc:
        nexus_cli.main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out == f"nexus {project}\n"


def _native(monkeypatch, tmp_path, *, experts=0, kernel="fused", output="ready", ready_overrides=None):
    engine = tmp_path / "test-engine"
    model = tmp_path / "unrelated-name.gguf"
    engine.touch()
    model.touch()
    configs = []

    def diagnosis(c):
        assert c.expert_window_mib == c.dense_window_mib == 0
        assert c.weight_only == "fused" and not c.repack
        assert c.k_cache == c.v_cache == "f32"
        return {
            "backend": "CPU",
            "weight_only": kernel,
            "activation_policy": "f32_weight_dot",
            "repack": False,
            "k_cache": "f32",
            "v_cache": "f32",
            "metadata": {"payload_complete": True, "expert_count": experts},
        }

    def ready(session):
        c = session.config
        configs.append(c)
        hello = {
            "backend": "CPU",
            "flow_protocol": 2,
            "weight_only": kernel,
            "repack": False,
            "requested_k_cache": "f32",
            "requested_v_cache": "f32",
            "expert_window_mib": c.expert_window_mib,
            "dense_window_mib": c.dense_window_mib,
        }
        hello.update(ready_overrides or {})
        return hello

    def generate(_, prompt, **kwargs):
        assert prompt == "Hello" and kwargs["chat"] and not kwargs["cache"] and not kwargs["reuse"]
        return {"output": output}

    monkeypatch.setattr(NativeConfig, "diagnose", diagnosis)
    monkeypatch.setattr(NexusSession, "start", ready)
    monkeypatch.setattr(NexusSession, "generate", generate)
    return ["native", "--engine", str(engine), "--model", str(model), "Hello"], configs


@pytest.mark.parametrize("experts,kernel", [(0, "fused"), (256, "fused"), (0, "reference"), (8, "reference")])
def test_native_default_window_and_output(tmp_path, monkeypatch, capsys, experts, kernel):
    argv, configs = _native(monkeypatch, tmp_path, experts=experts, kernel=kernel)
    assert nexus_cli.main(argv) == 0
    assert capsys.readouterr().out == "ready\n"
    (c,) = configs
    assert c.weight_only == kernel
    assert (c.expert_window_mib, c.dense_window_mib) == ((1536, 0) if experts else (0, 1536))


def test_native_no_window_does_not_hide_empty_output(tmp_path, monkeypatch, capsys):
    argv, configs = _native(monkeypatch, tmp_path, output="")
    assert nexus_cli.main(argv + ["--window-mib", "0"]) != 0
    assert configs[0].expert_window_mib == configs[0].dense_window_mib == 0
    assert "no text" in capsys.readouterr().err


@pytest.mark.parametrize(
    "change",
    [
        {"weight_only": "reference"},
        {"requested_k_cache": "f16"},
        {"expert_window_mib": 0},
        {"backend": "Vulkan"},
    ],
)
def test_worker_must_match_diagnosis(tmp_path, monkeypatch, change):
    argv, _ = _native(monkeypatch, tmp_path, experts=3, ready_overrides=change)
    assert nexus_cli.main(argv) != 0


def test_reject_backend_default(tmp_path, monkeypatch):
    argv, configs = _native(monkeypatch, tmp_path, kernel="off")
    assert nexus_cli.main(argv) != 0
    assert not configs


@pytest.mark.parametrize("bad", ["not-a-box", "0,0,1", "0,0,2,1", "0.5,0,0,1", "nan,0,1,1"])
def test_edit_invalid_bounds(bad):
    with pytest.raises(SystemExit) as exc:
        nexus_cli.main(["edit", "source.png", "hi", "--region", bad])
    assert exc.value.code == 2


def test_draw_edit_through_real_api(tmp_path, monkeypatch):
    # Keep both the CLI and the Python API real. Only stub the heavy model backend.
    api = pytest.importorskip("nexus_image.api")
    monkeypatch.setattr(api, "resolve_resource_profile", lambda *a, **k: SimpleNamespace(default_steps=5))
    calls = []

    def backend(prompt, **kwargs):
        calls.append(kwargs)
        Path(kwargs["output_path"]).write_bytes(b"fixture")
        return {"profile": kwargs["profile"]}

    monkeypatch.setattr(api, "generate_with_z_image_turbo", backend)
    target = tmp_path / "nested" / "draw.png"
    edited = tmp_path / "edit.png"
    assert nexus_cli.main(["draw", "scene", "--width", "512", "--height", "384", "-o", str(target)]) == 0
    assert (calls[0]["width"], calls[0]["height"]) == (512, 384)
    assert nexus_cli.main(["edit", str(target), "detail", "--region", ".1,.2,.6,.7", "-o", str(edited)]) == 0
    assert calls[1]["bbox"] == (0.1, 0.2, 0.6, 0.7)
    assert calls[1]["base_image"] == str(target)
    assert edited.read_bytes() == b"fixture"
