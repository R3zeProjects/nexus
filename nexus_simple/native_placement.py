"""Conservative, read-only what-if planner for *immutable Nexus weight ranges*.

No I/O, no driver calls, no prefetch or change to a live graph. The native
allocator must still reserve and re-check the real size at execution time.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Transfer:
    """Profiled candidate. Amounts are bytes; times are nanoseconds.

    length counts logical bytes, allocation includes the aligned mapping or
    actual destination allocation and staging is additional host scratch.
    Assume source stays resident through completion. Do not count it as freed.
    """

    source: str
    destination: str
    length: int
    allocation: int
    staging: int
    uses: int
    direct_ns: int
    resident_ns: int
    setup_ns: int
    bandwidth_bytes_s: int


@dataclass(frozen=True)
class Decision:
    move: bool
    reason: str
    host_extra: int = 0
    device_extra: int = 0
    expected_saving_ns: int | None = None


def advise(candidate: Transfer, *, ready: dict, host_room: int | None, device_room: int | None = None,
           route_known=False, fence_complete=False) -> Decision:
    """One advisory decision, not a reservation or permission to move unowned memory.

    Pass net *additional* headroom after caps, reserves, in-flight copies,
    storage padding, other live owners, and future scratch. Unknown is not 0.
    Conflicting requests need a serialized allocation ledger, not independent
    calls reusing the same snapshot. No target GPU precision path in v0.7.0.
    """
    t = candidate
    if (t.source, t.destination) not in {("file", "host"), ("host", "device")}:
        return Decision(False, "unsupported_route")
    values = (t.length, t.allocation, t.staging, t.uses, t.direct_ns, t.resident_ns,
              t.setup_ns, t.bandwidth_bytes_s)
    if any(type(x) is not int or x < 0 for x in values):
        raise ValueError("use nonnegative integer observations")
    if t.length == 0 or t.allocation < t.length:
        raise ValueError("invalid or undercharged allocation")
    if route_known is not True or fence_complete is not True:
        return Decision(False, "unconfirmed_or_busy")
    if t.destination == "device":
        if ready.get("weight_only") != "off" or ready.get("backend") != "Vulkan":
            return Decision(False, "ineligible_device_path")
        if not ready.get("gpu"):
            return Decision(False, "missing_device")
    host = t.staging + (t.allocation if t.destination == "host" else 0)
    device = t.allocation if t.destination == "device" else 0
    if type(host_room) is not int or host_room < host:
        return Decision(False, "host_headroom_unknown_or_insufficient")
    if device and (type(device_room) is not int or device_room < device):
        return Decision(False, "device_headroom_unknown_or_insufficient")
    if not t.uses or not t.bandwidth_bytes_s or not t.direct_ns or not t.resident_ns:
        return Decision(False, "no_profile_or_reuse")
    # Conservative: charge the full transfer and synchronization; do not
    # presume perfect overlap. Require >=10% end-to-end benefit over direct.
    transfer_ns = (t.length * 10**9 + t.bandwidth_bytes_s - 1) // t.bandwidth_bytes_s
    direct = t.uses * t.direct_ns
    saved = direct - (t.uses * t.resident_ns + t.setup_ns + transfer_ns)
    if saved * 10 < direct:
        return Decision(False, "prefer_direct", expected_saving_ns=saved)
    return Decision(True, "candidate_only", host, device, saved)
