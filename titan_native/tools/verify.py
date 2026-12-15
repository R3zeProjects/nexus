"""Reproduce the native gates through S26 in isolation. No old checkout is required."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from audit import (
    APP_OBJECT,
    LINK_LIBS,
    ORIGIN,
    ROOT,
    Rejected,
    check_env,
    check_link,
    digest,
    dynamic,
    evidence,
    executions,
    require,
    runtime_image,
    tree,
)

FLAGS = ["-G", "Unix Makefiles"]
PUBLIC = [("control", item) for item in ("arguments", "frames", "capacity", "live", "pipe")]
PUBLIC += [
    ("ple", item)
    for item in (
        "behavior",
        "header",
        "reject",
        "read",
        "errors",
        "project",
        "limits",
        "arithmetic",
        "gate",
        "gate_errors",
        "conv",
        "conv_errors",
        "step",
        "step_errors",
    )
]
PUBLIC += [("qwen4_hc", item) for item in ("behavior", "rejects")]
PUBLIC += [("catalog", item) for item in ("cli", "live", "requests", "closed")]
PUBLIC += [("weights", item) for item in ("content", "arguments", "errors", "pipe")]
PUBLIC += [("decoder", item) for item in ("content", "arguments", "errors", "pipe")]
PUBLIC += [("decoder", "mha")]
PUBLIC += [("completion", item) for item in ("content", "arguments", "errors", "pipe")]
PUBLIC += [("resident", item) for item in ("lifecycle", "opening", "grammar", "channel")]
PUBLIC += [("stream", item) for item in ("stream", "pieces", "rejection", "active")]
PUBLIC += [("prefix", item) for item in ("reuse", "quotas", "rejection", "active")]
PUBLIC += [("checkpoint", item) for item in ("restore", "quotas", "rejection", "active")]
PUBLIC += [("delta", item) for item in ("restore", "quotas", "rejection", "active")]
PUBLIC += [("chat", item) for item in ("behavior", "state", "rejection", "active")]
PUBLIC += [("answers", item) for item in ("behavior", "quotas", "rejection", "active")]
PUBLIC += [
    (kind, item)
    for kind in ("q4", "q41", "q5", "q51", "q4k", "q6k", "q5k", "q3k", "q2k")
    for item in ("behavior", "rejection", "active")
]
PUBLIC += [("qcpu", item) for item in ("id", "raw", "reject", "isolate")]
PUBLIC += [("qcpu_text", item) for item in ("behavior", "stopping", "rejects")]
PUBLIC += [("qcpu_chat", item) for item in ("behavior", "stopping", "rejects", "parallel")]
PUBLIC += [("dense", item) for item in ("plan", "scan", "rejection", "isolation")]
PUBLIC += [("qwen2", item) for item in ("behavior", "rejection", "isolation")]
PUBLIC += [("qwen4", item) for item in ("behavior", "markers", "rejection")]
PUBLIC += [("quant", item) for item in ("behavior", "rejection", "active")]


def run(argv, cwd, env, log, success=True, timeout=600):
    result = subprocess.run(
        [str(s) for s in argv],
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        check=False,
    )
    log.write_bytes(result.stdout)
    require((result.returncode == 0) == success, "unexpected command result: " + log.name)
    return result.stdout.decode("utf-8", errors="replace")


def configure(source, build, tests, debug):
    return [
        "cmake",
        *FLAGS,
        "-S",
        source,
        "-B",
        build,
        "-DCMAKE_BUILD_TYPE=" + ("Debug" if debug else "Release"),
        "-DTITAN_SANITIZE=" + ("ON" if debug else "OFF"),
        "-DBUILD_TESTING=" + ("ON" if tests else "OFF"),
        *([] if tests else ["-DCMAKE_DISABLE_FIND_PACKAGE_Python3=TRUE"]),
    ]


def compile_one(source, build, jobs, env, *, tests=True, debug=False):
    build.mkdir()
    run(configure(source, build, tests, debug), build, env, build / "configure.log")
    run(
        ["cmake", "--build", build, "--parallel", jobs],
        build,
        env,
        build / "build.log",
        timeout=1800,
    )
    proof = evidence(source, build, tests, debug)
    if tests:
        xml = build / "results.xml"
        run(
            [
                "ctest",
                "--test-dir",
                build,
                "--output-on-failure",
                "--no-tests=error",
                "--output-junit",
                xml,
            ],
            build,
            env,
            build / "test.log",
        )
        proof.update(executions(source, xml))
        print(build.name, proof["cases"], "tests; skipped", proof["skipped"], flush=True)
    else:
        cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
        require(
            "Python3_EXECUTABLE" not in cache and "CMAKE_DISABLE_FIND_PACKAGE_Python3" in cache,
            "packaging build requested a Python interpreter",
        )
    return proof


def negative(source, build, work, env):
    work.mkdir()
    for stem in (
        "wire",
        "catalog",
        "ple",
        "ple_read",
        "ple_project",
        "ple_gate",
        "ple_conv",
        "ple_residual",
        "ple_step",
        "qwen4_hc_init",
        "qwen4_hc_prenorm",
        "qwen4_hc_combine",
        "weights",
        "numeric",
        "q8",
        "q4",
        "q4_1",
        "q5",
        "q5_1",
        "decoder",
        "decoder_schema",
        "prefix",
        "checkpoints",
        "delta",
        "answers",
        "chat",
        "text",
        "tokenizer",
        "tokenizer_index",
        "qwen2_lex",
        "qwen2_index",
        "qwen2_bpe",
        "dense_schema",
        "dense_budget",
        "dense_scan",
        "qcpu",
        "completion",
        "prepared",
        "session_frame",
        "admission",
        "guard",
        "watch",
    ):
        case = work / ("incomplete-" + stem)
        shutil.copytree(source, case, ignore=shutil.ignore_patterns(stem + ".cpp"))
        missing = run(
            configure(case, work / ("broken-" + stem), False, False),
            work,
            env,
            work / ("bad-" + stem + ".log"),
            False,
        )
        require("src/" + stem + ".cpp" in missing, "wrong missing-source diagnosis")
    for mode, flag in (
        ("bad-flags", "-DCMAKE_CXX_FLAGS_RELEASE=-I/nonexistent"),
        ("bad-libraries", "-DCMAKE_EXE_LINKER_FLAGS=-lforeign"),
        ("shared", "-DBUILD_SHARED_LIBS=ON"),
        ("lto", "-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON"),
    ):
        log = run(
            [*configure(source, work / mode, False, False), flag],
            work,
            env,
            work / (mode + ".log"),
            False,
        )
        require("External compiler and linker" in log, "wrong dependency override failure")
    cmd = check_link((build / "CMakeFiles/nexus-titan.dir/link.txt").read_text(encoding="utf-8"))
    # Re-link only isolated, verified inputs. Never touch the real source or target files.
    for omitted in (
        "libnext_wire.a",
        "libtitan_catalog.a",
        "libtitan_weights.a",
        "libtitan_numeric.a",
        "libtitan_decoder.a",
        "libnext_text.a",
        "libtitan_tokenizer.a",
        "libtitan_completion.a",
        "libtitan_resident.a",
        "libnext_admission.a",
        "libnext_guard.a",
        "libtitan_watch.a",
    ):
        for variant in ("missing", "changed"):
            folder = work / (omitted + "-" + variant)
            dst = folder / APP_OBJECT
            dst.parent.mkdir(parents=True)
            shutil.copyfile(build / APP_OBJECT, dst)
            for lib in LINK_LIBS:
                if lib != omitted:
                    shutil.copyfile(build / lib, folder / lib)
            if variant == "changed":
                (folder / omitted).write_bytes(b"not an archive\n")
            output = run(cmd, folder, env, folder / "relink.log", False)
            require(
                omitted in output and not (folder / "nexus-titan").exists(),
                "unexpected archive resolution",
            )
    return {
        "source_absent": True,
        "archive_absent": True,
        "archive_changed": True,
        "checked_modules": [
            "next_wire",
            "titan_catalog",
            "titan_weights",
            "titan_numeric",
            "titan_decoder",
            "next_text",
            "titan_tokenizer",
            "titan_completion",
            "titan_resident",
            "next_admission",
            "next_guard",
            "titan_watch",
        ],
        "overrides_rejected": 4,
    }


def minimal(source, out, jobs, env):
    # This build has *no* test sources, Python scripts, earlier artifacts or sibling SDK.
    origin = out / "package-source"
    origin.mkdir()
    for folder in ("include", "src", "app"):
        shutil.copytree(source / folder, origin / folder)
    for name in (
        "CMakeLists.txt",
        "modules.cmake",
        "LICENSE",
        "COMMERCIAL-LICENSE.md",
        "UNICODE-LICENSE.txt",
    ):
        shutil.copyfile(source / name, origin / name)
    forbidden = (".py", ".o", ".a", ".so", ".obj", ".lib", ".dll", ".exe")
    require(
        not any(f.suffix in forbidden for f in origin.rglob("*")),
        "package contains a foreign file",
    )
    build = out / "package-build"
    build.mkdir()
    run(configure(origin, build, False, False), build, env, build / "configure.log")
    run(
        ["cmake", "--build", build, "--parallel", jobs],
        build,
        env,
        build / "build.log",
        timeout=1800,
    )
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
    require(
        "Python3_EXECUTABLE" not in cache and "CMAKE_DISABLE_FIND_PACKAGE_Python3" in cache,
        "packaging build requested Python",
    )
    proof = evidence(origin, build, False, False, authorized=source)
    prefix = out / "prefix"
    run(
        ["cmake", "--install", build, "--prefix", prefix],
        build,
        env,
        build / "install.log",
    )
    expected = {
        "bin/nexus-titan",
        "share/licenses/nexus-titan/LICENSE",
        "share/licenses/nexus-titan/COMMERCIAL-LICENSE.md",
        "share/licenses/nexus-titan/UNICODE-LICENSE.txt",
    }
    require(
        {x.relative_to(prefix).as_posix() for x in prefix.rglob("*") if x.is_file()} == expected,
        "unexpected install inventory",
    )
    for license_name in ("LICENSE", "COMMERCIAL-LICENSE.md", "UNICODE-LICENSE.txt"):
        require(
            digest(prefix / "share/licenses/nexus-titan" / license_name) == digest(source / license_name),
            "license missing or altered",
        )
    require(
        digest(runtime_image(prefix)) == proof["image_sha256"],
        "installed binary mismatch",
    )
    # Hide the exact build and source paths before launching from the relocated prefix.
    origin.rename(out / "parked-source")
    build.rename(out / "parked-build")
    moved = out / "relocated standalone"
    prefix.rename(moved)
    return moved, proof


def installed(moved, out):
    workspace = out / "external"
    workspace.mkdir()
    empty = workspace / "empty"
    empty.mkdir()
    home = workspace / "home"
    home.mkdir()
    traps = workspace / "canaries"
    traps.mkdir()
    probe = workspace / "canary.flag"
    env = {
        "PATH": str(empty),
        "HOME": str(home),
        "LC_ALL": "C.UTF-8",
        "TMPDIR": str(workspace),
    }
    exe = runtime_image(moved)
    pin = digest(exe)
    require(
        dynamic(exe) == ["libc.so.6", "libgcc_s.so.1", "libstdc++.so.6"]
        or set(dynamic(exe))
        <= {
            "libc.so.6",
            "libgcc_s.so.1",
            "libstdc++.so.6",
            "libm.so.6",
            "libpthread.so.0",
        },
        "runtime libraries",
    )
    # The decoys record only unexpected execution; no old program is used or needed.
    for key in (
        "positive-control",
        "nexus-engine",
        "nexus-engine-titan",
        "llama-cli",
        "llama-server",
        "python",
        "python3",
    ):
        path = traps / key
        path.write_text(
            '#!/bin/sh\nprintf "%s" "invoked" > "$TITAN_CANARY"\nexit 79\n',
            encoding="ascii",
        )
        path.chmod(0o700)
    env["TITAN_CANARY"] = str(probe)
    run(
        [traps / "positive-control"],
        workspace,
        env,
        workspace / "canary.log",
        False,
        10,
    )
    require(probe.read_text() == "invoked", "inactive canary")
    env["TITAN_CANARY"] = str(workspace / "unexpected.flag")
    for label, search in (("empty", empty), ("traps", traps)):
        env["PATH"] = str(search)
        for area, group in PUBLIC:
            run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    ROOT / "tests" / area / "process.py",
                    exe,
                    group,
                ],
                workspace,
                env,
                workspace / f"{label}-{area}-{group}.log",
                timeout=120,
            )
            require(
                digest(exe) == pin and not Path(env["TITAN_CANARY"]).exists(),
                "unexpected fallback or image",
            )
    old_only = workspace / "wrong-install"
    (old_only / "bin").mkdir(parents=True)
    shutil.copyfile(traps / "nexus-engine", old_only / "bin/nexus-engine")
    (old_only / "bin/nexus-engine").chmod(0o700)
    try:
        runtime_image(old_only)
    except Rejected:
        pass
    else:
        raise Rejected("missing image silently replaced")
    require(
        not Path(env["TITAN_CANARY"]).exists() and not list(home.iterdir()),
        "unexpected user state",
    )
    return {
        "worker_sha256": pin,
        "empty_path_cases": len(PUBLIC),
        "decoy_path_cases": len(PUBLIC),
        "decoys_launched": 0,
        "missing_image_rejected": True,
        "qwen2": "SYNTHETIC_BPE_LAYOUT_RAW_IDS_CPU",
        "model_inference": "SYNTHETIC_DENSE_CPU_Q4_0_Q4_1_Q5_0_Q5_1_Q8_0_Q4_K_Q6_K_Q5_K_Q3_K_Q2_K_NAMED_CHAT",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 17), default=4)
    parser.add_argument("--sanitize", action="store_true")
    args = parser.parse_args()
    require(sys.platform == "linux", "Linux x86-64 only")
    check_env(os.environ)
    out = args.out.resolve()
    require(
        not out.exists() and not out.is_relative_to(ROOT),
        "fresh, separate output directory required",
    )
    tree(ROOT)
    out.mkdir()
    env = dict(os.environ, LC_ALL="C.UTF-8", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    evidence_root = out / "source"
    shutil.copytree(ROOT, evidence_root)
    run(
        [
            sys.executable,
            "-B",
            "-m",
            "unittest",
            "discover",
            "-s",
            "../tests/control",
            "-p",
            "test_audit.py",
            "-v",
        ],
        evidence_root / "tools",
        env,
        out / "audit.log",
    )
    require("Ran 6 tests" in (out / "audit.log").read_text(), "control tests absent")
    result = {
        "scope": "QWEN2_IDS_AND_LITERAL_TEXT_CPU_AND_INSTALLED_CPU_Q4_0_Q4_1_Q5_0_Q5_1_Q8_0_Q4_K_Q6_K_Q5_K_Q3_K_Q2_K_MATRICES",
        "origin_sha256": ORIGIN,
        "inference": "SYNTHETIC_DENSE_CPU_ANSWERS",
        "qwen2_chat": "EXPLICIT_SINGLE_TURN_CHATML_ON_SYNTHETIC_DENSE_CPU",
        "qwen4_vocab": "VOCABULARY_ONLY_NO_GENERATION",
        "q4_1": "MATRICES_ONLY_FLOAT_ACTIVATIONS",
        "q5_0": "MATRICES_ONLY_FLOAT_ACTIVATIONS",
        "q5_1": "MATRICES_ONLY_FLOAT_ACTIVATIONS",
        "q4_k": "MATRICES_ONLY_FLOAT_ACTIVATIONS",
        "q5_k": "MATRICES_ONLY_FLOAT_ACTIVATIONS",
        "q3_k": "MATRICES_ONLY_FLOAT_ACTIVATIONS",
        "q2_k": "MATRICES_ONLY_FLOAT_ACTIVATIONS",
        "q6_k": "MATRICES_ONLY_FLOAT_ACTIVATIONS",
        "q4_0": "MATRICES_ONLY_FLOAT_ACTIVATIONS",
        "q8_0": "MATRICES_ONLY_FLOAT_ACTIVATIONS",
        "trained_weights": "NOT RUN BY THIS OFFLINE SUITE",
        "text": "RESIDENT_UTF8_V1_V2_AND_OPT_IN_KV_V3_V4_V5_V6_V7",
        "snapshots": "PRIVATE_V4_RAW_V5_DELTA_OPTIONAL_V6_V7",
        "prefix": "PRIVATE_EXACT_TOKENS",
        "answers": "OPT_IN_V6_V7_PER_MODEL_NAMESPACE_LIMIT_IDS_LRU_TTL",
        "chat": "OPT_IN_V7_SINGLE_TURN_NAMED_ONLY",
        "streaming": "PER_PIECE_BYTES_WITH_TERMINAL_RESULT",
        "cancellation": "CLIENT_MARKER_AND_COOPERATIVE_DEADLINE",
        "cluster": "NOT RUN",
        "windows": "NOT RUN",
        "gpu": "NOT RUN",
        "audit_cases": 6,
        "leak_sanitizer": "NOT RUN",
    }
    result["release"] = compile_one(evidence_root, out / "release", args.jobs, env)
    result["negative"] = negative(evidence_root, out / "release", out / "negative", env)
    if args.sanitize:
        checks = dict(
            env,
            ASAN_OPTIONS="detect_leaks=0:halt_on_error=1",
            UBSAN_OPTIONS="halt_on_error=1",
        )
        result["asan_ubsan"] = compile_one(evidence_root, out / "sanitize", args.jobs, checks, debug=True)
    else:
        result["asan_ubsan"] = "NOT RUN"
    prefix, result["packaging_build"] = minimal(evidence_root, out, args.jobs, env)
    result["installed"] = installed(prefix, out)
    require(
        result["installed"]["worker_sha256"] == result["packaging_build"]["image_sha256"],
        "wrong installed image",
    )
    tree(ROOT)
    tree(evidence_root)
    (out / "report.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="ascii")
    print(
        "S26 QWEN2_CHAT_AND_IDS_AND_LITERAL_TEXT_CPU_AND_INSTALLED_CPU_Q4_0_Q4_1_Q5_0_Q5_1_Q8_0_Q4_K_Q6_K_Q5_K_Q3_K_Q2_K_MATRICES: synthetic fixture. All requested local gates passed."
    )


if __name__ == "__main__":
    main()
