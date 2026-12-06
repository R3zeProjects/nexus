"""Tests for `deploy` (build/deploy/test/bug-list) and `configurate` (dependency audit/setup)."""
from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from nexus_simple import ConsoleThinkingObserver, NexusMemory
from nexus_simple.local_llm import LocalLLMClient, LocalLLMReply


class OpsModesTests(unittest.TestCase):
    def test_deploy_build_test_pass_and_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "app"
            (app_dir / "tests").mkdir(parents=True)
            (app_dir / "pyproject.toml").write_text("[project]\nname='demo'\nversion='0.1.0'\n", encoding="utf-8")
            (app_dir / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
            (app_dir / "tests" / "test_app.py").write_text(
                "import unittest\nfrom app import add\n"
                "class T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n",
                encoding="utf-8",
            )
            with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
                dry = mem.deploy(app_dir, dry_run=True)
                self.assertEqual(dry["status"], "dry_run")
                self.assertEqual(len(dry["stages"]), 2)

                rep = mem.deploy(
                    app_dir,
                    deploy_cmd=f'"{sys.executable}" -c "import app; assert app.add(1, 2) == 3"',
                    use_llm_diagnosis=False,
                )
                self.assertEqual(rep["status"], "passed")
                self.assertEqual(rep["bugs_count"], 0)
                self.assertEqual([s["stage"] for s in rep["stages"]], ["build", "deploy", "test"])

    def test_deploy_failure_builds_structured_bug_list_and_streams(self):
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "buggy_app"
            (app_dir / "tests").mkdir(parents=True)
            (app_dir / "pyproject.toml").write_text("[project]\nname='buggy'\nversion='0.1.0'\n", encoding="utf-8")
            (app_dir / "calc.py").write_text("def mul(a, b):\n    return a + b  # intentional bug\n", encoding="utf-8")
            (app_dir / "tests" / "test_calc.py").write_text(
                "import unittest\nfrom calc import mul\n"
                "class T(unittest.TestCase):\n"
                "    def test_mul_fail(self):\n        self.assertEqual(mul(3, 4), 12)\n"
                "    def test_zero_fail(self):\n        self.assertEqual(mul(5, 0), 0)\n",
                encoding="utf-8",
            )
            with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
                buf = io.StringIO()
                obs = ConsoleThinkingObserver(buf)
                events = []
                with patch.object(
                    LocalLLMClient,
                    "chat",
                    return_value=LocalLLMReply("BUG-001/002 root cause: mul() adds instead of multiplying.", 30, 12, 2.0),
                ):
                    for ev in mem.stream_deploy(app_dir):
                        events.append(ev)
                        obs(ev)
                rep = events[-1].meta["result"]
                self.assertEqual(rep["status"], "failed")
                self.assertGreaterEqual(rep["bugs_count"], 2)
                titles = " ".join(b["title"] for b in rep["bug_list"])
                self.assertIn("test_mul_fail", titles)
                self.assertIn("BUG-001", rep["bug_list"][0]["bug_id"])
                self.assertIn("mul() adds", rep["diagnosis"])
                self.assertIn("[DEPLOY", buf.getvalue())
                self.assertIn("[BUG", buf.getvalue())
                self.assertTrue(any("BUG-001" in t["text"] for t in mem.working_context()["recent_turns"]))

    def test_configurate_audit_install_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            (proj / "requirements.txt").write_text("numpy>=1.0\nfictional_dep_xyz>=2.0.0\n", encoding="utf-8")

            with NexusMemory(embed_provider="hash_offline", use_bpcn=False) as mem:
                audit = mem.configure(proj, binaries=("python",), require_cuda=False)
                self.assertEqual(audit["status"], "needs_action")
                by_name = {c["name"]: c for c in audit["checks"]}
                self.assertEqual(by_name["numpy"]["status"], "ok")
                self.assertEqual(by_name["fictional_dep_xyz"]["status"], "missing")
                self.assertIn("pip install", by_name["fictional_dep_xyz"]["install_cmd"])

                # Verify apply=True installs and runs post-install verification cleanly
                installed_state = {"fictional_dep_xyz": False}

                def fake_run(cmd, **kw):
                    if "fictional_dep_xyz" in str(cmd):
                        installed_state["fictional_dep_xyz"] = True
                    return {"command": cmd, "returncode": 0, "ok": True, "wall_ms": 5.0, "stdout": "installed", "stderr": "", "timed_out": False}

                def fake_ver(name):
                    if name == "fictional_dep_xyz":
                        return "2.1.0" if installed_state["fictional_dep_xyz"] else None
                    return "1.26.0"

                with patch("nexus_simple.runtimes.ops_modes._run_step_cmd", side_effect=fake_run), patch(
                    "nexus_simple.runtimes.ops_modes._installed_pkg_version", side_effect=fake_ver
                ):
                    applied = mem.configurate(proj, binaries=(), apply=True)
                self.assertEqual(applied["status"], "configured")
                app_by_name = {c["name"]: c for c in applied["checks"]}
                self.assertEqual(app_by_name["fictional_dep_xyz"]["status"], "installed")
                self.assertEqual(app_by_name["fictional_dep_xyz"]["installed"], "2.1.0")

    def test_cli_deploy_and_configurate_subcommands(self):
        repo_root = Path(__file__).resolve().parents[1]
        r_dep = subprocess.run(
            [sys.executable, "-m", "nexus_simple.cli", "--no-bpcn", "deploy", ".", "--dry-run", "--no-llm"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_dep.returncode, 0, r_dep.stderr)
        self.assertEqual(json.loads(r_dep.stdout)["status"], "dry_run")

        r_cfg = subprocess.run(
            [sys.executable, "-m", "nexus_simple.cli", "--no-bpcn", "configurate", "."],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_cfg.returncode, 0, r_cfg.stderr)
        self.assertIn("environment", json.loads(r_cfg.stdout))


if __name__ == "__main__":
    unittest.main()
