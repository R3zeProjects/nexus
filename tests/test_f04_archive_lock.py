"""Regression: an independent writer waits for the current transaction, even across a local read."""

import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import nexus_f04
from nexus_f04.archive import ArchiveFormatError, ColdArchive
from nexus_f04.documents import Snapshot

_WRITE = """
import sqlite3
import sys
sys.path.insert(0,sys.argv[1])
from nexus_f04.archive import ColdArchive
from nexus_f04.documents import Snapshot

store = ColdArchive.open('store.db', 'test', timeout_ms=0)
try:
    receipt = store.write('second', Snapshot(()), retain=True)
except sqlite3.OperationalError as exc:
    if 'locked' not in str(exc).lower():
        raise
    print('busy')
else:
    print(receipt.revision)
"""


class ArchiveLockChecks(unittest.TestCase):
    def test_writer_waits_for_transaction_after_local_read(self):
        with tempfile.TemporaryDirectory() as work:

            def writer():
                result = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-I",
                        "-S",
                        "-c",
                        _WRITE,
                        str(Path(nexus_f04.__file__).resolve().parents[1]),
                    ],
                    cwd=work,
                    text=True,
                    capture_output=True,
                    timeout=20,
                    check=True,
                )
                return result.stdout.strip()

            path = Path(work) / "store.db"
            archive = ColdArchive.create(path, "test")
            receipt = archive.write("first", Snapshot(()), retain=True)
            with closing(sqlite3.connect(path, isolation_level=None)) as editor:
                editor.execute("BEGIN IMMEDIATE")
                self.assertEqual(writer(), "busy")
                peer = ColdArchive.open(path, "test")
                self.assertEqual(peer.lookup("first", allowed=True), receipt)
                self.assertEqual(writer(), "busy")
                editor.rollback()
            self.assertEqual(writer(), "2")
            self.assertEqual(archive.audit(allowed=True).batches, 2)

    def test_invalid_regular_file(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "unrelated.dat"
            content = b"not a database" * 1024
            path.write_bytes(content)
            with self.assertRaises(ArchiveFormatError):
                ColdArchive.open(path, "test")
            self.assertEqual(path.read_bytes(), content)
