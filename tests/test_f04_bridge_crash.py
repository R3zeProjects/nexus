"""At each process cut, P2 already holds synthetic originals. Never reuse a real profile."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import nexus_f04
from nexus_f04.archive import ColdArchive
from nexus_f04.bridge import ArchiveBridge
from nexus_f04.documents import Key, Material
from nexus_f04.prepared import PreparedStore
from nexus_f04.transfer import Scope, TransferPlan

SCRIPT = """
import os,sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,sys.argv[1])
from nexus_f04.archive import ColdArchive
from nexus_f04.bridge import ArchiveBridge
from nexus_f04.prepared import PreparedStore
from nexus_f04.transfer import Scope
from nexus_f04 import _archive_records
root,store_id,target,cut=sys.argv[2:]
scope=Scope("local","user","g1","archive")
p=PreparedStore.open(Path(root)/"in",scope,expected_store_id=store_id)
a=ColdArchive.open(Path(root)/"out.db",scope.namespace)
bridge=ArchiveBridge(p,a,expected_archive_id=target,authority_revision=lambda:1)
def allowed(q):
    if cut=="access" and getattr(q,"phase",None)=="access":
        os._exit(79)
    if cut=="release" and getattr(q,"phase",None)=="release":
        os._exit(79)
    return q.scope==scope
def after(f,label):
    def wrapped(*args,**kwargs):
        result=f(*args,**kwargs)
        if cut==label:
            os._exit(79)
        return result
    return wrapped
r=p.lookup("input",check=allowed)
with patch.object(PreparedStore,"load",after(PreparedStore.load,"source")), \\
     patch.object(_archive_records,"append",after(_archive_records.append,"transaction")), \\
     patch.object(ColdArchive,"write",after(ColdArchive.write,"commit")):
    proof=bridge.save("input",r,retain=True,check=allowed)
    restored=bridge.load("input",proof,check=allowed)
    print(restored.digest)
"""


class Recovery(unittest.TestCase):
    def test_new_reader_and_writer_around_cold_commit(self):
        parent = Path(nexus_f04.__file__).resolve().parents[1]
        for phase in ("access", "source", "transaction", "commit", "release"):
            with self.subTest(phase=phase), TemporaryDirectory() as d:
                root = Path(d)
                scope = Scope("local", "user", "g1", "archive")
                m = Material(Key("local", "user", "X", 1), "real-source", "🌒\r\ntest  ")
                plan = TransferPlan(scope, "input", (m, m))
                p = PreparedStore.create(root / "in", scope)
                a = ColdArchive.create(root / "out.db", scope.namespace)
                r = p.prepare(plan, retain=True, check=lambda q, scope=scope: q.scope == scope)
                args = [sys.executable, "-IBS", "-c", SCRIPT, str(parent), d, p.store_id, a.store_id]
                result = subprocess.run(
                    [*args, phase],
                    cwd=d,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=30,
                    check=False,
                )
                self.assertEqual(result.returncode, 79, result.stderr)
                issuer = ArchiveBridge(p, a, expected_archive_id=a.store_id, authority_revision=lambda: 1)
                found = issuer.lookup("input", r, check=lambda q, scope=scope: q.scope == scope)
                self.assertEqual(found is not None, phase in ("commit", "release"))
                self.assertEqual(a.audit(allowed=True).batches, int(found is not None))
                for _ in range(2):
                    recovered = subprocess.run(
                        [*args, "retry"],
                        cwd=d,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        timeout=30,
                        check=False,
                    )
                    self.assertEqual(recovered.returncode, 0, recovered.stderr)
                    self.assertEqual(recovered.stdout.strip(), plan.digest.encode("ascii"))
                    self.assertEqual(a.audit(allowed=True).batches, 1)


if __name__ == "__main__":
    unittest.main()
