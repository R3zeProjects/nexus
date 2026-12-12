"""Reproduce the isolated Vulkan Q5 window A/B. Only run with matching local binaries."""
import argparse
import json
from pathlib import Path
import subprocess


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path, nargs="+")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    binary = args.binary.resolve()
    data = []
    for model in args.model:
        for mode in ("f32", "wide"):
            cmd = [str(binary), str(model), str(binary.with_name(f"nexus-q5-{mode}.spv")), str(args.device)]
            if mode == "wide":
                cmd.append("--wide")

            def run(*options, error=False):
                p = subprocess.run(cmd + list(options), capture_output=True, text=True, timeout=120)
                if error:
                    check(p.returncode == 1 and not p.stdout and "budget" in p.stderr, "bad budget accepted")
                    return
                check(p.returncode in (0, 2), p.stderr or "probe failed")
                j = json.loads(p.stdout)
                j["exit"] = p.returncode
                check(j["allocations"] == j["frees"] == 1 and j["heap_released_live_bytes"] == 0,
                      "allocation leak")
                check(j["heap_live_bytes"] == j["allocation_bytes"] == j["heap_peak_bytes"],
                      "incorrect device accounting")
                check(j["input_unchanged"] and not j["production_enabled"], "unsafe result")
                check((p.returncode == 2) == bool(j["ggml_f32_dot_bit_mismatch"] or
                      j["fixed_fma_tree_bit_mismatch"] or j["expanded_bit_mismatch"]), "mismatch not surfaced")
                return j

            cases = {}
            reference = None
            for compact in (False, True):
                flags = ["--compact"] if compact else []
                sizes = {}
                for n in (96, 8, 7):
                    j = run("--tile-rows", str(n), *flags)
                    check(j["selected_rows"] == 96 and j["dots_checked"] == 288, "coverage")
                    check(j["tile_rows"] == n and j["dispatches"] == (96+n-1)//n, "tail or re-dispatch")
                    if compact:
                        check(not j["expanded_checked"] and j["expanded_bit_mismatch"] is None, "false readback")
                    else:
                        check(j["expanded_checked"] == 96*j["width"] and j["expanded_bit_mismatch"] == 0,
                              "stored-code mismatch")
                    identity = tuple(j[k] for k in ("outputs_fnv1a64_le", "tensor", "device_name",
                                     "fixed_fma_tree_bit_mismatch", "ggml_f32_dot_bit_mismatch", "exit"))
                    reference = reference or identity
                    check(reference == identity, "output changed with tiling or readback mode")
                    sizes[n] = j["allocation_bytes"]
                    cases[("compact" if compact else "verify")+str(n)] = j
                check(sizes[8] <= sizes[96], "backend grew the smaller descriptor")
                capped = run("--tile-rows", "96", "--budget-bytes", str(sizes[8]), *flags)
                check(capped["allocation_bytes"] <= sizes[8] and
                      capped["outputs_fnv1a64_le"] == reference[0], "padded budget bypassed")
                cases["capped_compact" if compact else "capped_verify"] = capped
            run("--budget-bytes", "1", error=True)
            data.append({"fixture": model.name, "variant": mode, "rejected_one_byte_budget": True, "runs": cases})
    print(json.dumps({"scope": "operator A/B only; exit 2 records arithmetic non-parity, not GPU admission",
                      "comparisons": data}, indent=2))


if __name__ == "__main__":
    main()
