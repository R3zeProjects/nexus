"""S0–S26 source, build and installed-image evidence. This is not an inference test."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ORIGIN = "5218b29a8dfa559400facad9e9791413e85db94c98a3ec667b88b851fc870073"
ROOT = Path(__file__).resolve().parents[1]
APP_OBJECT = "CMakeFiles/nexus-titan.dir/app/main.cpp.o"
LINK_LIBS = [
    "libtitan_control.a",
    "libtitan_resident.a",
    "libnext_wire.a",
    "libnext_session.a",
    "libnext_flow.a",
    "libtitan_completion.a",
    "libtitan_decoder.a",
    "libtitan_numeric.a",
    "libtitan_weights.a",
    "libtitan_tokenizer.a",
    "libtitan_catalog.a",
    "libnext_source.a",
    "libnext_execution.a",
    "libnext_manifest.a",
    "libnext_routing.a",
    "libnext_text.a",
    "libnext_admission.a",
    "libtitan_watch.a",
    "libnext_guard.a",
    "libnext_ledger.a",
    "libnext_scalar.a",
]
SYSTEM = {
    "libc.so.6",
    "libm.so.6",
    "libstdc++.so.6",
    "libgcc_s.so.1",
    "libpthread.so.0",
}
SANITIZERS = {"libasan.so.8", "libubsan.so.1"}
BAD = re.compile(
    r"(?i)(?:nexus_llama|lib(?:llama|ggml|gguf)\b|(?:llama|ggml|gguf)[._/-]|-l(?:llama|ggml|gguf)\b|"
    r"fetchcontent|externalproject|add_subdirectory\s*\(|"
    r"(?<![\w:])(?:dlopen|dlmopen|execve?|execvp|execlp?|execvpe|fexecve|posix_spawnp?|fork|vfork|"
    r"system|popen|socket|connect|sendto|getaddrinfo)(?=@|\s|$))"
)
MODULES = {
    "admission",
    "batch",
    "context",
    "decode",
    "execution",
    "flow",
    "guard",
    "history",
    "layers",
    "ledger",
    "manifest",
    "pages",
    "routing",
    "scalar",
    "session",
    "source",
    "state",
    "text",
    "transport",
    "views",
    "wire",
}
ARCHIVES = {"libnext_" + name + ".a" for name in MODULES} | {
    "libtitan_control.a",
    "libtitan_catalog.a",
    "libtitan_weights.a",
    "libtitan_decoder.a",
    "libtitan_numeric.a",
    "libtitan_tokenizer.a",
    "libtitan_completion.a",
    "libtitan_resident.a",
    "libtitan_watch.a",
}


class Rejected(RuntimeError):
    pass


def require(ok, reason):
    if not ok:
        raise Rejected(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_dependency(text):
    require(not BAD.search(text), "unexpected dependency or external service")


def check_env(env):
    keys = (
        "CC",
        "CXX",
        "CXXFLAGS",
        "CPPFLAGS",
        "CFLAGS",
        "LDFLAGS",
        "CPATH",
        "C_INCLUDE_PATH",
        "CPLUS_INCLUDE_PATH",
        "LIBRARY_PATH",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "LD_AUDIT",
        "CMAKE_GENERATOR",
        "CMAKE_TOOLCHAIN_FILE",
        "CMAKE_PROJECT_INCLUDE",
        "CMAKE_PROJECT_INCLUDE_BEFORE",
        "CMAKE_CXX_COMPILER_LAUNCHER",
        "CMAKE_PREFIX_PATH",
    )
    require(not any(env.get(k) for k in keys), "inherited build override")


def check_origins(root):
    origin = root / "SOURCE-MAP.json"
    require(digest(origin) == ORIGIN, "wrong source ledger")
    table = json.loads(origin.read_text(encoding="utf-8"))["sha256_by_origin"]
    require(len(table) == 85, "origin count")
    for key, meta in table.items():
        path = root / key
        require(
            path.is_file()
            and not path.is_symlink()
            and path.resolve().is_relative_to(root.resolve())
            and digest(path) == meta["sha256"],
            "inherited file changed",
        )
    return table


def check_needed(libs, sanitize=False):
    allow = SYSTEM | (SANITIZERS if sanitize else set())
    require({"libc.so.6", "libstdc++.so.6"} <= libs <= allow, "unexpected runtime libraries")
    if sanitize:
        require(SANITIZERS <= libs, "sanitizers are not linked")


def check_link(cmd):
    args = shlex.split(cmd)
    check_dependency(cmd)
    require(args and args[0] in ("/usr/bin/c++", "/usr/bin/g++"), "unexpected linker driver")
    options = {
        "-O3",
        "-DNDEBUG",
        "-g",
        "-fsanitize=address,undefined",
        "-no-pie",
        "-pthread",
        "-Wl,--dependency-file=CMakeFiles/nexus-titan.dir/link.d",
    }
    content = [x for x in args[1:] if x not in options]
    require(
        content == [APP_OBJECT, "-o", "nexus-titan", *LINK_LIBS],
        "unexpected control link",
    )
    return args


def runtime_image(prefix):
    file = prefix / "bin/nexus-titan"
    require(
        file.is_file()
        and not file.is_symlink()
        and not file.parent.is_symlink()
        and os.access(file, os.X_OK)
        and file.resolve().is_relative_to(prefix.resolve()),
        "missing explicit image",
    )
    return file


def text(argv):
    return subprocess.check_output(argv, stdin=subprocess.DEVNULL, encoding="utf-8", timeout=60)


def dynamic(exe, sanitize=False):
    table = text(["readelf", "-d", exe])
    require(
        not re.search(r"\((?:RPATH|RUNPATH|AUDIT|DEPAUDIT)\)", table),
        "runtime lookup override",
    )
    libs = set(re.findall(r"\(NEEDED\).*\[([^\]]+)\]", table))
    check_needed(libs, sanitize)
    check_dependency(text(["nm", "-D", "-u", exe]))
    return sorted(libs)


def tree(root):
    inherited = check_origins(root)
    expected = {name for name in inherited if name.endswith((".hpp", ".cpp"))}
    expected |= {
        "include/titan/control.hpp",
        "include/titan/catalog.hpp",
        "include/titan/catalog_layout.hpp",
        "include/titan/catalog_service.hpp",
        "src/catalog.cpp",
        "src/catalog_source.cpp",
        "src/catalog_layout.cpp",
        "app/catalog_service.cpp",
        "tests/catalog/unit.cpp",
        "include/titan/ple.hpp",
        "src/ple.cpp",
        "tests/ple/index.cpp",
        "include/titan/ple_read.hpp",
        "src/ple_read.cpp",
        "tests/ple/fixture.hpp",
        "tests/ple/read.cpp",
        "include/titan/ple_project.hpp",
        "src/ple_project.cpp",
        "tests/ple/project.cpp",
        "include/titan/ple_gate.hpp",
        "src/ple_gate.cpp",
        "tests/ple/gate.cpp",
        "include/titan/ple_conv.hpp",
        "src/ple_conv.cpp",
        "tests/ple/conv.cpp",
        "include/titan/ple_residual.hpp",
        "src/ple_residual.cpp",
        "tests/ple/residual.cpp",
        "include/titan/ple_step.hpp",
        "src/ple_step.cpp",
        "src/ple_conv_internal.hpp",
        "tests/ple/step.cpp",
        "include/titan/qwen4_hc_init.hpp",
        "src/qwen4_hc_init.cpp",
        "include/titan/qwen4_hc_init_service.hpp",
        "app/qwen4_hc_init_service.cpp",
        "tests/qwen4_hc/init.cpp",
        "include/titan/qwen4_hc_prenorm.hpp",
        "src/qwen4_hc_prenorm.cpp",
        "include/titan/qwen4_hc_prenorm_service.hpp",
        "app/qwen4_hc_prenorm_service.cpp",
        "tests/qwen4_hc/prenorm.cpp",
        "include/titan/qwen4_hc_combine.hpp",
        "src/qwen4_hc_combine.cpp",
        "include/titan/qwen4_hc_combine_service.hpp",
        "app/qwen4_hc_combine_service.cpp",
        "tests/qwen4_hc/combine.cpp",
        "include/titan/ple_service.hpp",
        "app/ple_service.cpp",
        "include/titan/dense.hpp",
        "include/titan/dense_service.hpp",
        "app/dense_service.cpp",
        "src/dense_detail.hpp",
        "src/dense_schema.cpp",
        "src/dense_budget.cpp",
        "src/dense_scan.cpp",
        "src/weight_crc.hpp",
        "tests/dense/fixture.hpp",
        "tests/dense/schema.cpp",
        "tests/dense/budget.cpp",
        "tests/dense/scan.cpp",
        "include/titan/qcpu.hpp",
        "include/titan/qcpu_service.hpp",
        "app/qcpu_service.cpp",
        "src/qcpu_detail.hpp",
        "src/qcpu.cpp",
        "tests/qcpu/raw.cpp",
        "include/titan/qwen4.hpp",
        "include/titan/qwen4_service.hpp",
        "app/qwen4_service.cpp",
        "include/titan/qwen2.hpp",
        "include/titan/qwen2_chat.hpp",
        "include/titan/qwen2_service.hpp",
        "app/qwen2_service.cpp",
        "src/qwen4_lex.cpp",
        "src/qwen4_bpe.cpp",
        "src/qwen4_index.cpp",
        "src/qwen4_index.hpp",
        "src/qwen4_detail.hpp",
        "src/qwen4_marks.hpp",
        "src/qwen2_lex.cpp",
        "src/qwen2_index.cpp",
        "src/qwen2_bpe.cpp",
        "src/qwen2_chat.cpp",
        "src/qwen2_detail.hpp",
        "src/qwen2_categories.hpp",
        "src/qwen2_index.hpp",
        "tests/qwen2/fixture.hpp",
        "tests/qwen4/lex.cpp",
        "tests/qwen4/fixture.hpp",
        "tests/qwen4/index.cpp",
        "tests/qwen4/bpe.cpp",
        "tests/qwen2/lex.cpp",
        "tests/qwen2/index.cpp",
        "tests/qwen2/bpe.cpp",
        "tests/qwen2/chat.cpp",
        "include/titan/weights.hpp",
        "include/titan/weights_service.hpp",
        "app/weights_service.cpp",
        "src/weights.cpp",
        "src/weights_scan.cpp",
        "tests/weights/unit.cpp",
        "include/titan/numeric.hpp",
        "src/numeric.cpp",
        "include/titan/q8.hpp",
        "src/q8.cpp",
        "include/titan/q4.hpp",
        "include/titan/q4_1.hpp",
        "src/q4_1.cpp",
        "src/q4.cpp",
        "include/titan/q5.hpp",
        "src/q5.cpp",
        "include/titan/q5_1.hpp",
        "src/q5_1.cpp",
        "include/titan/q4_k.hpp",
        "include/titan/q5_k.hpp",
        "include/titan/q3_k.hpp",
        "include/titan/q2_k.hpp",
        "include/titan/q6_k.hpp",
        "src/q4_k.cpp",
        "src/q5_k.cpp",
        "src/q3_k.cpp",
        "src/q2_k.cpp",
        "src/q6_k.cpp",
        "src/q5_codes.hpp",
        "src/affine_k.hpp",
        "src/packed_layout.hpp",
        "tests/q4/block.cpp",
        "tests/q4/matrix.cpp",
        "tests/q4/matrix_cases.hpp",
        "tests/q41/block.cpp",
        "tests/q41/matrix.cpp",
        "tests/q5/block.cpp",
        "tests/q5/matrix.cpp",
        "tests/q51/block.cpp",
        "tests/q51/matrix.cpp",
        "tests/q4k/block.cpp",
        "tests/q5k/block.cpp",
        "tests/q3k/block.cpp",
        "tests/q2k/block.cpp",
        "tests/q6k/block.cpp",
        "tests/q4k/matrix.cpp",
        "tests/q5k/matrix.cpp",
        "tests/q3k/matrix.cpp",
        "tests/q2k/matrix.cpp",
        "tests/q6k/matrix.cpp",
        "tests/quant/block.cpp",
        "tests/quant/matrix.cpp",
        "tests/quant/decoder.cpp",
        "tests/numeric/fixture.hpp",
        "tests/numeric/unit.cpp",
        "include/titan/decoder.hpp",
        "include/titan/decoder_service.hpp",
        "src/decoder_detail.hpp",
        "src/decoder_schema.cpp",
        "src/decoder.cpp",
        "src/prefix.hpp",
        "include/titan/checkpoints.hpp",
        "src/checkpoints.cpp",
        "src/checkpoints.hpp",
        "tests/checkpoint/journal.cpp",
        "tests/checkpoint/owner.cpp",
        "include/titan/verification.hpp",
        "src/delta.cpp",
        "src/delta.hpp",
        "tests/delta/archive.cpp",
        "tests/delta/owner.cpp",
        "include/titan/answer_options.hpp",
        "include/titan/chat.hpp",
        "src/chat.cpp",
        "tests/chat/format.cpp",
        "tests/chat/owner.cpp",
        "src/answers.cpp",
        "src/answers.hpp",
        "tests/answers/table.cpp",
        "tests/answers/observed.hpp",
        "tests/answers/owner.cpp",
        "src/prefix.cpp",
        "tests/prefix/rows.cpp",
        "tests/prefix/owner.cpp",
        "app/decoder_service.cpp",
        "tests/decoder/unit.cpp",
        "include/titan/tokenizer.hpp",
        "src/tokenizer_detail.hpp",
        "src/tokenizer.cpp",
        "src/tokenizer_index.cpp",
        "tests/tokenizer/unit.cpp",
        "include/titan/completion.hpp",
        "include/titan/completion_service.hpp",
        "src/completion.cpp",
        "app/completion_service.cpp",
        "tests/completion/unit.cpp",
        "include/titan/prepared.hpp",
        "include/titan/session_frame.hpp",
        "include/titan/resident_service.hpp",
        "src/completion_detail.hpp",
        "src/prepared.cpp",
        "src/session_frame.cpp",
        "app/plain_json.hpp",
        "app/resident_service.cpp",
        "tests/resident/frame.cpp",
        "tests/resident/prepared.cpp",
        "include/titan/watch.hpp",
        "src/watch.cpp",
        "tests/stream/decoder.cpp",
        "tests/stream/watch.cpp",
        "app/control.cpp",
        "app/frame.cpp",
        "app/main.cpp",
        "tests/control/unit.cpp",
    }
    actual = {
        f.relative_to(root).as_posix()
        for f in root.rglob("*")
        if f.is_file() and f.suffix in (".h", ".hpp", ".c", ".cpp", ".a", ".so", ".o", ".obj", ".lib")
    }
    require(actual == expected, "unexpected source or binary")
    for f in root.rglob("*"):
        require(not f.is_symlink(), "external source link")
    for name in expected:
        raw = (root / name).read_text(encoding="utf-8")
        check_dependency("\n".join(re.findall(r"(?m)^\s*#\s*include[^\n]+", raw)))
    for name in ("modules.cmake", "CMakeLists.txt"):
        check_dependency((root / name).read_text(encoding="utf-8"))
    return expected


def compile_evidence(root, build, tests, authorized=None):
    source = tree(authorized if authorized is not None else root)
    if authorized is not None:
        require(not tests, "minimal package cannot claim unit tests")
        allowed = {s for s in source if not s.startswith("tests/")} | {
            "CMakeLists.txt",
            "modules.cmake",
            "LICENSE",
            "COMMERCIAL-LICENSE.md",
            "UNICODE-LICENSE.txt",
        }
        present = {f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file()}
        require(
            present == allowed
            and all(
                not (root / f).is_symlink() and digest(root / f) == digest(authorized / f) for f in present
            ),
            "wrong minimal package",
        )
    expected = {k for k in source if k.endswith(".cpp") and (tests or not k.startswith("tests/"))}
    commands = json.loads((build / "compile_commands.json").read_text(encoding="utf-8"))
    seen = set()
    for entry in commands:
        f = Path(entry["file"]).resolve(strict=True)
        require(
            f.is_relative_to(root) and Path(entry["directory"]).resolve() == build,
            "foreign compilation",
        )
        key = f.relative_to(root).as_posix()
        require(key in expected and key not in seen, "unexpected source unit")
        seen.add(key)
        cmd = entry["command"]
        check_dependency(cmd)
        args = shlex.split(cmd)
        require(
            args[0] in ("/usr/bin/g++", "/usr/bin/c++")
            and "-std=c++23" in args
            and "-Werror" in args
            and "-fno-fast-math" in args,
            "wrong toolchain or checks",
        )
        if key in ("src/ple_conv.cpp", "src/qwen4_hc_combine.cpp"):
            require("-ffp-contract=off" in args, "Direct f32 ops cannot fuse mul+add")
        include = [
            x
            for x in args
            if x.startswith(
                (
                    "-I",
                    "-isystem",
                    "-include",
                    "-imacros",
                    "-idirafter",
                    "-fplugin",
                    "@",
                )
            )
        ]
        require(include == ["-I" + str(root / "include")], "unexpected source search path")
        obj = build / entry["output"]
        require(
            obj.is_file() and not obj.is_symlink() and obj.resolve().is_relative_to(build),
            "missing object",
        )
        dep = Path(str(obj) + ".d").read_text(encoding="utf-8").replace("\\\n", " ")
        check_dependency(dep)
        for token in shlex.split(dep.partition(":")[2]):
            header = Path(token).resolve(strict=True)
            require(
                any(
                    header.is_relative_to(x)
                    for x in (
                        root,
                        Path("/usr/include"),
                        Path("/usr/lib/gcc"),
                        Path("/usr/lib/linux/uapi/x86/asm"),
                    )
                ),
                "header outside system and package",
            )
    require(expected == seen, "partial compilation")
    return len(seen)


def evidence(root, build, tests=True, sanitize=False, authorized=None):
    units = compile_evidence(root, build, tests, authorized)
    libs = sorted(build.glob("lib*.a"))
    require({x.name for x in libs} == ARCHIVES, "unexpected or missing archive")
    programs = [
        build / "nexus-titan",
        *sorted(f for f in build.glob("test_*") if f.is_file()),
    ]
    expected_programs = {"nexus-titan"}
    if tests:
        expected_programs |= {
            "test_" + name
            for name in [
                "admission",
                "batch",
                "budget",
                "catalog",
                "checkpoint_journal",
                "checkpoint_owner",
                "delta_archive",
                "delta_owner",
                "answers_table",
                "answers_owner",
                "chat_format",
                "chat_owner",
                "completion",
                "context",
                "control",
                "decode",
                "decoder",
                "execution",
                "flow",
                "guard",
                "history",
                "layers",
                "manifest",
                "numeric",
                "q4_block",
                "q4_matrix",
                "q41_block",
                "q41_matrix",
                "q5_block",
                "q5_matrix",
                "q51_block",
                "q51_matrix",
                "q4k_block",
                "q5k_block",
                "q3k_block",
                "q2k_block",
                "q6k_block",
                "q4k_matrix",
                "q5k_matrix",
                "q3k_matrix",
                "q2k_matrix",
                "q6k_matrix",
                "qwen4_lex",
                "qwen4_index",
                "qwen4_bpe",
                "qwen2_lex",
                "qwen2_index",
                "qwen2_bpe",
                "qwen2_chat",
                "dense_schema",
                "dense_budget",
                "dense_scan",
                "qcpu_raw",
                "quant_block",
                "quant_matrix",
                "quant_decoder",
                "ownership",
                "pages",
                "ple_index",
                "ple_read",
                "ple_project",
                "ple_gate",
                "ple_conv",
                "ple_residual",
                "ple_step",
                "qwen4_hc_init",
                "qwen4_hc_prenorm",
                "qwen4_hc_combine",
                "prefix_owner",
                "prefix_rows",
                "prepared",
                "routing",
                "scalar",
                "session",
                "session_frame",
                "state",
                "stream",
                "text",
                "tokenizer",
                "transport",
                "views",
                "watch",
                "weights",
                "wire",
            ]
        }
    require({path.name for path in programs} == expected_programs, "program inventory")
    for path in libs + programs:
        check_dependency(text(["nm", "-C", path]))
    links = sorted(build.rglob("link.txt"))
    require(len(links) == len(libs) + len(programs), "link record inventory")
    for link in links:
        check_dependency(link.read_text(encoding="utf-8"))
    check_link((build / "CMakeFiles/nexus-titan.dir/link.txt").read_text(encoding="utf-8"))
    linked = text(["nm", "-C", programs[0]])
    for symbol in (
        "wire::Direct::next",
        "wire::Staged::next",
        "session::Coordinator::dispatch",
        "session::Scan::find",
        "session::ByLength::find",
        "control::v1::serve",
        "titan::catalog::v1::serve(",
        "titan::qwen4::hc::v1::initialize(",
        "titan::qwen4::hc::v1::once(",
        "titan::qwen4::hc::v1::attn_prenorm(",
        "titan::qwen4::hc::v1::prenorm_once(",
        "titan::qwen4::hc::v1::combine(",
        "titan::qwen4::hc::v1::combine_once(",
        "titan::ple::v1::once(",
        "titan::ple::v1::read_once(",
        "titan::ple::v1::read(",
        "titan::ple::v1::project_once(",
        "titan::ple::v1::project(",
        "titan::ple::v1::gate_once(",
        "titan::ple::v1::gate(",
        "titan::ple::v1::conv_once(",
        "titan::ple::v1::convolve(",
        "titan::ple::v1::residual(",
        "titan::ple::v1::step_once(",
        "titan::ple::v1::step(",
        "titan::ple::v1::Index::bind(",
        "titan::ple::v1::Index::rows(",
        "titan::catalog::v1::scan(",
        "titan::catalog::v1::inspect(",
        "titan::catalog::v1::File::read(",
        "titan::weights::v1::Store::open(",
        "titan::weights::v1::Store::read(",
        "titan::weights::v1::scan(",
        "titan::numeric::v1::read_row(",
        "titan::numeric::v1::matvec(",
        "titan::numeric::v1::q4::decode(",
        "titan::numeric::v1::q4_1::decode(",
        "titan::numeric::v1::q5::decode(",
        "titan::numeric::v1::q5_1::decode(",
        "titan::numeric::v1::q4_k::decode(",
        "titan::numeric::v1::q5_k::decode(",
        "titan::numeric::v1::q3_k::decode(",
        "titan::numeric::v1::q2_k::decode(",
        "titan::numeric::v1::q6_k::decode(",
        "titan::numeric::v1::q8::decode(",
        "titan::decoder::v1::detail::admit(",
        "titan::decoder::v1::run(",
        "titan::decoder::v1::once(",
        "titan::completion::v1::once(",
        "titan::completion::v1::generate(",
        "titan::completion::v1::prepare(",
        "titan::completion::v1::Prepared::answer(",
        "titan::completion::v1::Prepared::snapshot(",
        "titan::service::v1::serve(",
        "titan::service::v1::parse(",
        "titan::service::v1::advance(",
        "titan::completion::v1::Prepared::stream(",
        "titan::service::v1::serve_live(",
        "titan::service::v1::parse_live(",
        "titan::decoder::v1::detail::Prefix::start(",
        "titan::decoder::v1::detail::Prefix::append(",
        "titan::decoder::v1::detail::resume(",
        "titan::completion::v1::prepare_prefix(",
        "titan::completion::v1::Prepared::forget(",
        "titan::service::v1::serve_prefix(",
        "titan::service::v1::parse_prefix(",
        "titan::decoder::v1::detail::Journal::capture(",
        "titan::decoder::v1::detail::Journal::restore(",
        "titan::completion::v1::prepare_checkpoints(",
        "titan::completion::v1::Prepared::continue_from(",
        "titan::service::v1::serve_checkpoints(",
        "titan::service::v1::parse_checkpoints(",
        "titan::decoder::v1::detail::Delta::capture(",
        "titan::decoder::v1::detail::Delta::restore(",
        "titan::decoder::v1::detail::Delta::audit(",
        "titan::completion::v1::prepare_delta(",
        "titan::completion::v1::Prepared::audit_snapshots(",
        "titan::service::v1::serve_delta(",
        "titan::service::v1::parse_delta(",
        "titan::completion::v1::prepare_answers(",
        "titan::completion::v1::detail::Answers::get(",
        "titan::completion::v1::detail::Answers::put(",
        "titan::service::v1::serve_answers(",
        "titan::service::v1::parse_answers(",
        "titan::service::v1::parse_turn(",
        "titan::service::v1::serve_chat(",
        "titan::chat::v1::identify(",
        "titan::chat::v1::inspect(",
        "titan::chat::v1::render[abi:cxx11](",
        "titan::completion::v1::Prepared::turn(",
        "titan::live::v1::Watch::start(",
        "titan::live::v1::Watch::finish(",
        "titan::live::v1::Channel::marker(",
        "nexus::next::v1::guard::Gate::poll(",
        "nexus::next::v1::timeout_ms(",
        "titan::dense::v1::layout(",
        "titan::dense::v1::bind(",
        "titan::dense::v1::budget(",
        "titan::dense::v1::evaluate(",
        "titan::qcpu::v1::run(",
        "titan::qcpu::v1::detail::observe(",
        "titan::qcpu::v1::once(",
        "titan::qcpu::v1::run_text(",
        "titan::qcpu::v1::once_text(",
        "titan::qcpu::v1::run_chat(",
        "titan::qcpu::v1::once_chat(",
        "titan::qwen2::v1::encode_chat(",
        "titan::qwen4::v1::once(",
        "titan::qwen4::v1::load(",
        "titan::qwen4::v1::boundaries(",
        "titan::qwen4::v1::Vocabulary::encode(",
        "titan::qwen4::v1::Vocabulary::render[abi:cxx11](",
        "titan::qwen2::v1::once(",
        "titan::qwen2::v1::load(",
        "titan::qwen2::v1::boundaries(",
        "titan::qwen2::v1::Vocabulary::encode(",
        "titan::qwen2::v1::Vocabulary::render[abi:cxx11](",
        "titan::tokenizer::v1::load(",
        "titan::tokenizer::v1::Vocabulary::encode(",
        "titan::tokenizer::v1::Vocabulary::prompt(",
        "titan::tokenizer::v1::Vocabulary::render[abi:cxx11](",
        "nexus::next::v1::TextV1::encode(",
        "nexus::next::v1::Ledger::claim(",
    ):
        require(symbol in linked, "missing real operational boundary")
    return {
        "translation_units": units,
        "static_archives": len(libs),
        "executables": len(programs),
        "link_records": len(links),
        "symbol_tables": len(libs) + len(programs),
        "worker_link_inputs": LINK_LIBS,
        "needed": dynamic(programs[0], sanitize),
        "image_sha256": digest(programs[0]),
    }


def executions(root, xml):
    names = set((root / "tests/control/origin-tests.txt").read_text(encoding="ascii").splitlines())
    require(len(names) == 338, "unexpected baseline case count")
    names |= {"S0.C0" + str(n) for n in range(1, 7)}
    names |= {"S0.process." + name for name in ("arguments", "frames", "capacity", "live", "pipe")}
    names |= {f"PLE.A0{n}" for n in range(1, 4)}
    names |= {f"PLE.B0{n}" for n in range(1, 5)}
    names |= {f"PLE.C0{n}" for n in range(1, 5)}
    names |= {f"PLE.D0{n}" for n in range(1, 4)}
    names |= {f"PLE.E0{n}" for n in range(1, 4)}
    names |= {f"PLE.F0{n}" for n in range(1, 4)}
    names |= {f"PLE.G0{n}" for n in range(1, 4)}
    names |= {f"QWEN4_HC.A0{n}" for n in range(1, 5)}
    names |= {"QWEN4_HC.process.behavior", "QWEN4_HC.process.rejects"}
    names |= {f"QWEN4_HC.B0{n}" for n in range(1, 5)}
    names |= {"QWEN4_HC.prenorm.process.behavior", "QWEN4_HC.prenorm.process.rejects"}
    names |= {f"QWEN4_HC.C0{n}" for n in range(1, 3)}
    names |= {"QWEN4_HC.combine.process.behavior", "QWEN4_HC.combine.process.rejects"}
    names |= {
        "PLE.process." + name
        for name in (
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
    }
    names |= {f"S1.G{n:02}" for n in range(1, 16)}
    names |= {"S1.process." + name for name in ("cli", "live", "requests", "closed")}
    names |= {f"S2.W{n:02}" for n in range(1, 15)}
    names |= {"S2.process." + name for name in ("content", "arguments", "errors", "pipe")}
    names |= {f"S3.N{n:02}" for n in range(1, 12)}
    names |= {f"S3.D{n:02}" for n in range(1, 10)}
    names |= {"S3.process." + name for name in ("content", "arguments", "errors", "pipe")}
    names |= {f"S4.T{n:02}" for n in range(1, 10)}
    names |= {"S4.C01", "S4.D10"}
    names |= {"S4.process." + name for name in ("content", "arguments", "errors", "pipe")}
    names |= {f"S5a.{group}0{n}" for group in ("A", "B") for n in range(1, 5)}
    names |= {"S5a.process." + name for name in ("lifecycle", "opening", "grammar", "channel")}
    names |= {f"S5b.{group}0{n}" for group in ("A", "B") for n in range(1, 5)}
    names |= {"S5b.process." + name for name in ("stream", "pieces", "rejection", "active")}
    names |= {f"S7.{group}0{n}" for group in ("A", "B") for n in range(1, 5)}
    names |= {"S7.process." + name for name in ("reuse", "quotas", "rejection", "active")}
    names |= {f"S8.{group}0{n}" for group in ("A", "B") for n in range(1, 5)}
    names |= {"S8.process." + name for name in ("restore", "quotas", "rejection", "active")}
    names |= {f"S9.A0{n}" for n in range(1, 5)}
    names |= {f"S9.B0{n}" for n in range(1, 4)}
    names |= {"S9.process." + name for name in ("restore", "quotas", "rejection", "active")}
    names |= {f"S11.{group}0{n}" for group in ("A", "B") for n in range(1, 4)}
    names |= {"S11.process." + name for name in ("behavior", "state", "rejection", "active")}
    names |= {f"S10.A0{n}" for n in range(1, 6)}
    names |= {f"S10.B0{n}" for n in range(1, 4)}
    names |= {"S10.process." + name for name in ("behavior", "quotas", "rejection", "active")}
    names.add("S17.P01")
    for stage in ("S12", "S13", "S14", "S15", "S16", "S17", "S18", "S19", "S20", "S21"):
        names |= {f"{stage}.{group}0{n}" for group in ("A", "B") for n in range(1, 7)}
        names |= {f"{stage}.C0{n}" for n in range(1, 5)}
        names |= {stage + ".process." + name for name in ("behavior", "rejection", "active")}
    names |= {f"S22.{group}0{n}" for group in ("A", "B", "C") for n in range(1, 7)}
    names |= {f"S23.{group}0{n}" for group in ("A", "C") for n in range(1, 7)}
    names |= {f"S24.A0{n}" for n in range(1, 8)}
    names |= {"S24.process." + name for name in ("id", "raw", "reject", "isolate")}
    names |= {"S25.process." + name for name in ("behavior", "stopping", "rejects")}
    names |= {f"Q4V.{group}0{n}" for group in ("A", "B", "C") for n in range(1, 4)}
    names |= {"Q4V.process." + name for name in ("behavior", "markers", "rejection")}
    names |= {f"S26.A0{n}" for n in range(1, 4)}
    names.add("S26.projection_pair")
    names |= {"S26.process." + name for name in ("behavior", "stopping", "rejects", "parallel")}
    names |= {f"S23.B0{n}" for n in range(1, 5)}
    names |= {"S23.process." + name for name in ("plan", "scan", "rejection", "isolation")}
    names |= {"S22.process." + name for name in ("behavior", "rejection", "isolation")}
    suite = ET.parse(xml).getroot()
    cases = suite.findall("testcase")
    require(
        suite.tag == "testsuite"
        and int(suite.get("tests")) == len(cases) == len(names)
        and {case.get("name") for case in cases} == names,
        "wrong CTest cases",
    )
    for key in ("errors", "failures", "disabled", "skipped"):
        require(int(suite.get(key, "0")) == 0, "CTest incomplete")
    for case in cases:
        require(
            case.get("status") == "run"
            and not any(case.find(k) is not None for k in ("skipped", "failure", "error")),
            "failed or unexecuted case",
        )
        for key in ("system-out", "system-err"):
            require(
                not re.search(
                    r"\b(?:not[ _-]+run|skip(?:ped)?)\b",
                    case.findtext(key, ""),
                    re.IGNORECASE,
                ),
                "non-execution message",
            )
    return {
        "cases": len(cases),
        "skipped": 0,
        "inventory_sha256": hashlib.sha256(("\n".join(sorted(names)) + "\n").encode("ascii")).hexdigest(),
        "junit_sha256": digest(xml),
    }
