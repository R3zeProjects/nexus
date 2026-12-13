from dataclasses import replace

import pytest

from nexus_simple.native_placement import Transfer, advise

BASE = Transfer("file", "host", 1024, 4096, 1024, 5, 4000, 1000, 100, 1_000_000_000)
KNOWN = dict(ready={"weight_only": "fused", "backend": "CPU"}, host_room=5120,
             route_known=True, fence_complete=True)


def test_current_and_destination_coexist():
    plan = advise(BASE, **KNOWN)
    assert plan.move and plan.host_extra == 5120 and plan.expected_saving_ns == 13876
    for smaller in (5119, None):
        assert not advise(BASE, **{**KNOWN, "host_room": smaller}).move
    for key in ("route_known", "fence_complete"):
        assert not advise(BASE, **{**KNOWN, key: False}).move
    assert not advise(replace(BASE, setup_ns=20000), **KNOWN).move
    assert not advise(replace(BASE, uses=0), **KNOWN).move
    assert not advise(replace(BASE, bandwidth_bytes_s=0), **KNOWN).move
    with pytest.raises(ValueError):
        advise(replace(BASE, allocation=100), **KNOWN)


def test_no_strict_gpu_and_no_unbudgeted_staging():
    move = replace(BASE, source="host", destination="device")
    assert not advise(move, **KNOWN, device_room=4096).move
    generic = {**KNOWN, "ready": dict(weight_only="off", backend="Vulkan", gpu="Vulkan0")}
    assert not advise(move, **generic).move
    assert not advise(move, **generic, device_room=4095).move
    assert not advise(move, **{**generic, "host_room": 1023}, device_room=4096).move
    plan = advise(move, **generic, device_room=4096)
    assert plan.move and plan.device_extra == 4096 and plan.host_extra == 1024
