"""S0 A/B. Contract before implementation: provenance, no fallback, binary boundaries."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from audit import (
    Rejected,
    check_dependency,
    check_env,
    check_link,
    check_needed,
    check_origins,
    runtime_image,
)

ROOT = Path(__file__).resolve().parents[2]


class Independent(unittest.TestCase):
    def invalid(self, fn, *args):
        with self.assertRaises((Rejected, FileNotFoundError)):
            fn(*args)

    def test_isolated_origins(self):
        self.assertEqual(len(check_origins(ROOT)), 85)
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            origin = folder / "SOURCE-MAP.json"
            origin.write_bytes((ROOT / "SOURCE-MAP.json").read_bytes())
            self.invalid(check_origins, folder)
            manifest = json.loads(origin.read_text())
            manifest["sha256_by_origin"] = {}
            origin.write_text(json.dumps(manifest))
            self.invalid(check_origins, folder)

    def test_header_symbol_loader_and_network_inputs(self):
        for text in (
            "#include <llama.h>",
            "/tmp/nexus_llama/include/",
            "libllama.a",
            "U llama_decode",
            "ggml_backend_init",
            "-lggml",
            "#include <gguf.h>",
            "libggml-cpu.so",
            "add_subdirectory(external)",
            "FetchContent_Declare(y)",
            "ExternalProject_Add(foo)",
            "dlopen@GLIBC_2.34",
            "execve@GLIBC_2.2.5",
            "posix_spawnp",
            "system@GLIBC_2.2.5",
            "socket@GLIBC_2.2.5",
        ):
            self.invalid(check_dependency, text)
        check_dependency("libnext_session.a /usr/include/c++/14/string std::filesystem::path")

    def test_allowlist_is_closed(self):
        check_needed({"libc.so.6", "libm.so.6", "libstdc++.so.6"})
        for libs in (
            set(),
            {"libstdc++.so.6"},
            {"libc.so.6", "other.so"},
            {"libc.so.6", "libllama.so"},
            {"libc.so.6", "libpython3.12.so"},
            {"libc.so.6", "/opt/libc.so.6"},
        ):
            self.invalid(check_needed, libs)

    def test_explicit_link(self):
        cmd = (
            "/usr/bin/c++ -O3 CMakeFiles/nexus-titan.dir/app/main.cpp.o -o nexus-titan "
            "libtitan_control.a libtitan_resident.a libnext_wire.a libnext_session.a libnext_flow.a "
            "libtitan_completion.a libtitan_decoder.a libtitan_numeric.a "
            "libtitan_weights.a libtitan_tokenizer.a libtitan_catalog.a "
            "libnext_source.a libnext_execution.a libnext_manifest.a libnext_routing.a "
            "libnext_text.a libnext_admission.a libtitan_watch.a libnext_guard.a libnext_ledger.a libnext_scalar.a"
        )
        check_link(cmd)
        for extra in (
            " -lllama",
            " libexternal.a",
            " -lbackend",
            " /outside/foo.o",
            " -L/another/path",
            " -Wl,-rpath,/foreign",
            " @flags",
            " -fplugin=override",
        ):
            self.invalid(check_link, cmd + extra)
        self.invalid(check_link, cmd.replace("libnext_wire.a", "libfallback.a"))
        self.invalid(check_link, cmd.replace("libtitan_catalog.a", "libfallback.a"))
        self.invalid(check_link, cmd.replace("libtitan_weights.a", "libfallback.a"))
        self.invalid(check_link, cmd.replace("libtitan_decoder.a", "libfallback.a"))
        self.invalid(check_link, cmd.replace("libtitan_numeric.a", "libfallback.a"))
        self.invalid(check_link, cmd.replace("libnext_ledger.a", "libfallback.a"))
        self.invalid(check_link, cmd.replace("libnext_text.a", "libfallback.a"))
        self.invalid(check_link, cmd.replace("libtitan_tokenizer.a", "libfallback.a"))
        self.invalid(check_link, cmd.replace("libtitan_completion.a", "libfallback.a"))
        self.invalid(check_link, cmd.replace("libtitan_resident.a", "libfallback.a"))
        for lib in ("libnext_admission.a", "libnext_guard.a", "libtitan_watch.a"):
            self.invalid(check_link, cmd.replace(lib, "libfallback.a"))

    def test_no_inherited_override(self):
        for key in (
            "CC",
            "CXX",
            "CXXFLAGS",
            "CPPFLAGS",
            "LDFLAGS",
            "CPATH",
            "LD_PRELOAD",
            "C_INCLUDE_PATH",
            "CPLUS_INCLUDE_PATH",
            "CMAKE_GENERATOR",
            "CMAKE_TOOLCHAIN_FILE",
            "CMAKE_PROJECT_INCLUDE",
            "CMAKE_PREFIX_PATH",
            "LIBRARY_PATH",
            "LD_LIBRARY_PATH",
            "CMAKE_CXX_COMPILER_LAUNCHER",
        ):
            self.invalid(check_env, {key: "override"})
        check_env({"PATH": "/usr/bin", "LANG": "C"})

    def test_missing_expected_image_is_terminal(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "bin").mkdir()
            for name in ("nexus-engine", "nexus-engine-titan", "llama-cli"):
                (root / "bin" / name).write_text("wrong")
            self.invalid(runtime_image, root)
            (root / "bin/nexus-titan").symlink_to(root / "bin/nexus-engine")
            self.invalid(runtime_image, root)
