"""Tests for universal polyglot support across Deploy, Configurate, Plan, Goal, and Context modes."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from nexus_simple import NexusMemory
from nexus_simple.context.intent_buffer import IntentEntry, find_response_issues
from nexus_simple.local_llm import LocalLLMClient, LocalLLMReply
from nexus_simple.runtimes.agent_modes import _is_single_artifact_goal
from nexus_simple.runtimes.ops_modes import _detect_stack_and_defaults, extract_bugs_from_logs


class PolyglotUniversalModesTests(unittest.TestCase):
    def test_extract_bugs_across_major_compilers_and_runners(self):
        ts_log = "src/Game.tsx(92,5): error TS2322: Type 'number' is not assignable to type 'never'."
        ts_bugs = extract_bugs_from_logs("build", ts_log, "", 2)
        self.assertEqual(len(ts_bugs), 1)
        self.assertEqual(ts_bugs[0].location, "src/Game.tsx:92")
        self.assertIn("TS2322", ts_bugs[0].title)

        rs_log = "error[E0308]: mismatched types\n  --> src/main.rs:14:9\n"
        rs_bugs = extract_bugs_from_logs("build", "", rs_log, 101)
        self.assertEqual(len(rs_bugs), 1)
        self.assertEqual(rs_bugs[0].location, "src/main.rs:14")
        self.assertIn("E0308", rs_bugs[0].title)

        cpp_log = "engine.cpp:44:10: error: 'x' was not declared in this scope"
        cpp_bugs = extract_bugs_from_logs("build", "", cpp_log, 1)
        self.assertEqual(cpp_bugs[0].location, "engine.cpp:44")

        cs_log = "Program.cs(22,9): error CS1002: ; expected"
        cs_bugs = extract_bugs_from_logs("build", cs_log, "", 1)
        self.assertEqual(cs_bugs[0].location, "Program.cs:22")
        self.assertIn("CS1002", cs_bugs[0].title)

        go_log = "main.go:18:2: undefined: foo\n--- FAIL: TestRouter (0.00s)"
        go_bugs = extract_bugs_from_logs("test", go_log, "", 1)
        self.assertGreaterEqual(len(go_bugs), 1)

        vitest_log = " FAIL src/game.test.tsx"
        js_bugs = extract_bugs_from_logs("test", vitest_log, "", 1)
        self.assertEqual(js_bugs[0].location, "src/game.test.tsx")

    def test_detect_stack_and_configurate_polyglot_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, setup_fn, exp_stack in [
                ("rust_app", lambda d: (d / "Cargo.toml").write_text("[package]\nname='r'\n", encoding="utf-8"), "rust"),
                ("go_app", lambda d: (d / "go.mod").write_text("module demo\n", encoding="utf-8"), "go"),
                ("cpp_app", lambda d: (d / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.20)\n", encoding="utf-8"), "cpp"),
                ("java_app", lambda d: (d / "pom.xml").write_text("<project></project>\n", encoding="utf-8"), "java"),
                ("net_app", lambda d: (d / "App.csproj").write_text("<Project></Project>\n", encoding="utf-8"), "dotnet"),
            ]:
                sub = root / name
                sub.mkdir()
                setup_fn(sub)
                stack, cmds = _detect_stack_and_defaults(sub)
                self.assertEqual(stack, exp_stack)
                self.assertTrue(bool(cmds["build_cmd"]))

            # TypeScript/Node project audit via configurate
            ts_dir = root / "ts_app"
            ts_dir.mkdir()
            (ts_dir / "tsconfig.json").write_text("{}", encoding="utf-8")
            (ts_dir / "package.json").write_text(
                json.dumps({"name": "demo", "dependencies": {"react": "^19.0.0", "zod_missing_pkg": "^3.0.0"}}),
                encoding="utf-8",
            )
            mod_pkg = ts_dir / "node_modules" / "react"
            mod_pkg.mkdir(parents=True)
            (mod_pkg / "package.json").write_text('{"name":"react","version":"19.1.0"}', encoding="utf-8")

            with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
                cfg = mem.configurate(ts_dir, binaries=())
                self.assertEqual(cfg["status"], "needs_action")
                by_name = {c["name"]: c for c in cfg["checks"]}
                self.assertEqual(by_name["react"]["status"], "ok")
                self.assertEqual(by_name["react"]["installed"], "19.1.0")
                self.assertEqual(by_name["zod_missing_pkg"]["status"], "missing")
                self.assertIn("npm install zod_missing_pkg", by_name["zod_missing_pkg"]["install_cmd"])

    def test_deploy_captures_focused_line_window_for_deep_tsx_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = Path(tmp)
            lines = [f"const x{i}: number = {i};" for i in range(1, 120)]
            lines[91] = "badValue = 'oops'; // line 92 bug"
            (app / "Game.tsx").write_text("\n".join(lines), encoding="utf-8")

            def fake_cmd(cmd, **kw):
                return {
                    "command": str(cmd),
                    "returncode": 2,
                    "ok": False,
                    "wall_ms": 5.0,
                    "stdout": "Game.tsx(92,1): error TS2322: Type 'string' is not assignable to type 'number'.",
                    "stderr": "",
                    "timed_out": False,
                }

            with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
                with patch("nexus_simple.runtimes.ops_modes._run_step_cmd", side_effect=fake_cmd):
                    dep = mem.deploy(app, build_cmd="tsc --noEmit Game.tsx", use_llm_diagnosis=False)
                self.assertEqual(dep["status"], "failed")
                self.assertEqual(dep["bugs_count"], 1)
                self.assertIn(">  92 | badValue = 'oops';", dep["code_context"])

    def test_polyglot_artifact_detection_unclosed_fence_and_goal_stall_breaker(self):
        self.assertTrue(_is_single_artifact_goal("Build Game.tsx component in React TypeScript"))
        self.assertTrue(_is_single_artifact_goal("Реализуй игру на TypeScript + React в одном файле"))
        self.assertTrue(_is_single_artifact_goal("Implement ring buffer struct in main.rs Rust"))
        self.assertTrue(_is_single_artifact_goal("Write Go CLI worker in worker.go"))

        issues = find_response_issues(
            "```tsx\nexport function App() { return <div/>; }\n",
            [IntentEntry(1, "Create Game.tsx", 2.0, 1)],
        )
        self.assertTrue(any("unclosed markdown code block" in msg for msg in issues))

        # Goal Mode: repeated TS error at line 5 -> line focus + CRITICAL STALL WARNING + escalates reasoning_mode
        with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
            seen_calls = []

            def fake_chat(sys_p, user_p, **kw):
                seen_calls.append({"user": user_p, "mode": kw.get("reasoning_mode")})
                if len(seen_calls) <= 2:
                    return LocalLLMReply(
                        "```tsx\nconst a = 1;\nconst b = 2;\nconst c = 3;\nconst d = 4;\nconst err: number = 'x';\n```",
                        20,
                        15,
                        1.0,
                    )
                return LocalLLMReply(
                    "```tsx\nconst a = 1;\nconst b = 2;\nconst c = 3;\nconst d = 4;\nconst err: number = 5;\n```",
                    25,
                    15,
                    1.0,
                )

            def ts_verify(ans, _ctx):
                if "'x'" in ans:
                    return False, "Game.tsx(5,7): error TS2322: Type 'string' is not assignable to type 'number'."
                return True, "ok"

            with patch.object(LocalLLMClient, "chat", side_effect=fake_chat):
                rep = mem.run_goal(
                    "Create Game.tsx in TypeScript",
                    execution_mode="auto",
                    max_iterations=3,
                    verifier_fn=ts_verify,
                )
            self.assertTrue(rep["achieved"])
            self.assertEqual(rep["iterations_used"], 3)
            self.assertIn("[FAILING LINE CONTEXT]", seen_calls[1]["user"])
            self.assertIn("CRITICAL STALL WARNING", seen_calls[2]["user"])
            self.assertEqual(seen_calls[0]["mode"], "fast")
            self.assertEqual(seen_calls[2]["mode"], "thinking")


if __name__ == "__main__":
    unittest.main()
