"""S05: fresh processes with no working-tree imports, abrupt exits around a metadata commit."""

import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import nexus_f04
from nexus_f04.archive import ColdArchive
from nexus_f04.documents import Key, Material, Snapshot
from nexus_f04.hot import Candidate, HotView, Window

_CHILD = r"""
import os
import sqlite3
import sys
from unittest.mock import patch
sys.path.insert(0,sys.argv[1])
from nexus_f04.archive import ColdArchive
from nexus_f04.documents import Key, Material, Snapshot
from nexus_f04.hot import Candidate, HotView, Window

mode = sys.argv[2]
assert __debug__
snap = Snapshot(tuple(Material(Key("x", name, "doc", 1), name, "echo") for name in ("left", "right")))
left, right = (Window(ref, 0, 4) for ref in snap.references)
def grant(ref):
    return True

if mode == "init":
    store = ColdArchive.create("cold.db", "x")
    store.write("first", snap, retain=True)
    with HotView.create("hot.db", store, capacity=1) as view:
        view.promote(left, retain=True, priority=2, check=grant, rev=3)
else:
    store = ColdArchive.open("cold.db", "x")
    with HotView.open("hot.db", store, timeout_ms=0) as view:
        if mode in ("before", "after"):
            class Abrupt(sqlite3.Connection):
                def commit(self):
                    if self.total_changes:
                        if mode == "before":
                            os._exit(73)
                        super().commit()
                        os._exit(74)
                    super().commit()
            connect = sqlite3.connect
            with patch("sqlite3.connect", side_effect=lambda *a, **k: connect(*a, **k, factory=Abrupt)):
                view.promote(right, priority=9, check=grant, retain=True, rev=7)
            raise AssertionError("did not intercept writer")
        if mode == "writer":
            try:
                result = view.select((Candidate(left),), check=grant)
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc).lower():
                    raise
                print("busy")
            else:
                print(result.hits[0].hits)
        elif mode == "touch":
            print(view.select((Candidate(right),), check=grant).hits[0].hits)
        else:
            result = view.select((Candidate(left), Candidate(right)), touch=False, check=grant)
            hit, = result.hits
            print(hit.source, hit.excerpt, hit.created_rev, hit.hits, hit.record_id)
"""


class Recovery(unittest.TestCase):
    def test_H30_process_restart_and_commit_boundaries(self):
        with tempfile.TemporaryDirectory() as work:

            def phase(name, code=0):
                p = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-I",
                        "-S",
                        "-c",
                        _CHILD,
                        str(Path(nexus_f04.__file__).resolve().parents[1]),
                        name,
                    ],
                    cwd=work,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(p.returncode, code, p.stderr)
                return p.stdout.strip()

            phase("init")
            before = phase("inspect")
            self.assertEqual(before, "left echo 3 1 1")
            phase("before", 73)
            self.assertEqual(phase("inspect"), before)
            phase("after", 74)
            self.assertEqual(phase("inspect"), "right echo 7 1 2")
            self.assertEqual(phase("touch"), "2")
            self.assertEqual(phase("inspect"), "right echo 7 2 2")

    def test_H36_writer_stays_serialized_across_local_read(self):
        with tempfile.TemporaryDirectory() as work:

            def run(name):
                return subprocess.check_output(
                    [
                        sys.executable,
                        "-B",
                        "-I",
                        "-S",
                        "-c",
                        _CHILD,
                        str(Path(nexus_f04.__file__).resolve().parents[1]),
                        name,
                    ],
                    cwd=work,
                    text=True,
                    timeout=20,
                ).strip()

            run("init")
            store = ColdArchive.open(Path(work) / "cold.db", "x")
            snap = Snapshot((Material(Key("x", "left", "doc", 1), "left", "echo"),))
            left = Window(snap.references[0], 0, 4)
            path = Path(work) / "hot.db"
            with closing(sqlite3.connect(path, isolation_level=None)) as editor:
                editor.execute("BEGIN IMMEDIATE")
                self.assertEqual(run("writer"), "busy")
                with HotView.open(path, store) as peer:
                    (hit,) = peer.select(
                        (Candidate(left),), check=lambda ref: ref == left.reference, touch=False
                    ).hits
                    self.assertEqual(hit.hits, 1)
                self.assertEqual(run("writer"), "busy")
                editor.rollback()
            self.assertEqual(run("writer"), "2")
            self.assertEqual(run("inspect"), "left echo 3 2 1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
