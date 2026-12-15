"""Public P2 contract on disposable synthetic data only. Standard library only."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import stat
import subprocess
import sys
import unittest
from contextlib import closing
from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import nexus_f04
from nexus_f04 import _prepared_bytes as frames
from nexus_f04.bounds import QuotaError
from nexus_f04.documents import Key, Material
from nexus_f04.prepared import PreparedError, PreparedLimits, PreparedStore
from nexus_f04.transfer import Omission, Scope, TransferPlan

SCOPE = Scope("ns-private-871", "owner-private-981", "generation-private-300", "policy-private-004")
OP = "op-private-643"
MARK = "body-private-451"
SENSITIVE = [
    *(getattr(SCOPE, f.name) for f in fields(SCOPE)),
    OP,
    MARK,
    "source-private-259",
    "doc-private-392",
    "hold-private-729",
]


def permit(request):
    return request.scope == SCOPE


def item(doc="doc-private-392", text=MARK + "  🌒 \r\n e\u0301\u0000  ", version=1):
    return Material(Key(SCOPE.namespace, SCOPE.owner, doc, version), "source-private-259", text)


def plan(op=OP):
    m = item()
    base = TransferPlan(SCOPE, op, (m, m, item("blank", " \r\n "), item("last", "Астра  ")))
    return base.omit((Omission(base.parts[1].key, "hold-private-729"),))


def private_files(root):
    return sorted(root.glob("*.frame"))


def contents(root):
    # This helper is called only with all SQLite connections closed.
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in root.iterdir()}


def yes(store, p):
    return store.prepare(p, retain=True, check=permit)


def no_trace(value):
    b = value if isinstance(value, bytes) else repr(value).encode("utf-8")
    if any(secret.encode() in b for secret in SENSITIVE):
        raise AssertionError("private marker in auxiliary channel")


def interrupt(func):
    def wrapped(*args, **kwargs):
        func(*args, **kwargs)
        raise OSError("synthetic failure after file")

    return wrapped


class Prepared(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name) / "store"
        self.store = PreparedStore.create(self.root, SCOPE, timeout_ms=0)
        self.plan = plan()

    def reopen(self):
        return PreparedStore.open(self.root, SCOPE, expected_store_id=self.store.store_id, timeout_ms=0)

    def test_exact_restore_and_retry(self):
        self.assertIsNone(self.store.lookup(OP, check=permit))
        receipt = yes(self.store, self.plan)
        before = contents(self.root)
        store = self.reopen()
        self.assertEqual(receipt, store.lookup(OP, check=permit))
        self.assertEqual(yes(store, plan()), receipt)
        new = store.load(OP, receipt, check=permit)
        self.assertEqual(new, self.plan)
        self.assertEqual(new.snapshot.positions, (0, 0, 1, 2))
        self.assertEqual(new.snapshot.read(new.snapshot.references[0]), item().text)
        self.assertEqual(new.digest, receipt.plan_digest)
        self.assertEqual(new.slots, (0, None, 1))
        self.assertEqual((receipt.materials, receipt.parts), (4, 3))
        self.assertEqual(receipt.octets, private_files(self.root)[0].stat().st_size)
        self.assertEqual(before, contents(self.root))

    def test_forms_and_history(self):
        values = (
            TransferPlan(SCOPE, "a", ()),
            TransferPlan(SCOPE, "b", (item("D", "  "),), form="one"),
            TransferPlan(
                SCOPE,
                "c",
                (item("D", "🌒 Aster cyan! Aster amber? У Сириуса есть свет."),),
                form="document",
                max_chars=17,
                overlap=3,
            ),
            self.plan,
        )
        saved = [yes(self.store, p) for p in values]
        self.assertEqual([r.revision for r in saved], [1, 2, 3, 4])
        for p, r in zip(values, saved, strict=True):
            self.assertEqual(self.reopen().load(p.operation_id, r, check=permit), p)

    def test_auth_is_current_and_separate(self):
        log = []

        def check(q):
            no_trace(q)
            log.append((q.action, q.store_id, q.operation_id, q.plan_digest))
            return q.operation_id == OP and q.scope == SCOPE and q.store_id == self.store.store_id

        receipt = self.store.prepare(self.plan, retain=True, check=check)
        self.assertEqual(self.store.lookup(OP, check=check), receipt)
        self.assertEqual(self.store.load(OP, receipt, check=check), self.plan)
        self.assertEqual([t[0] for t in log], ["prepare"] * 2 + ["lookup"] * 2 + ["load"] * 2)
        self.assertEqual([t[3] for t in log], [self.plan.digest] * 2 + [None] + [self.plan.digest] * 3)
        for func in (
            lambda check: self.store.prepare(self.plan, retain=True, check=check),
            lambda check: self.store.lookup(OP, check=check),
            lambda check: self.store.load(OP, receipt, check=check),
        ):
            with self.assertRaises(PermissionError):
                func(lambda _: False)
            for check in (None, lambda _: 1, lambda _: "yes"):
                with self.assertRaises(TypeError):
                    func(check)
            seen = iter((True, False))
            with self.assertRaises(PermissionError):
                func(lambda _, seen=seen: next(seen))
        self.assertEqual(self.store.lookup(OP, check=permit), receipt)

    def test_no_implicit_retention(self):
        before = contents(self.root)
        with self.assertRaises(PermissionError):
            self.store.prepare(self.plan, check=permit)
        with self.assertRaises(TypeError):
            self.store.prepare(self.plan, retain=1, check=permit)
        with self.assertRaises(PermissionError):
            self.store.prepare(self.plan, retain=True, check=lambda _: False)
        self.assertEqual(before, contents(self.root))
        seen = iter((True, False))
        with self.assertRaises(PermissionError):
            self.store.prepare(self.plan, retain=True, check=lambda _, seen=seen: next(seen))
        self.assertIsNotNone(self.store.lookup(OP, check=permit))

    def test_check_runs_outside_transaction(self):
        def authorized(_query):
            with closing(sqlite3.connect(self.root / "catalog.sqlite", timeout=0)) as db:
                db.execute("BEGIN IMMEDIATE")
                db.rollback()
            return True

        receipt = self.store.prepare(self.plan, retain=True, check=authorized)
        self.assertEqual(self.store.load(OP, receipt, check=authorized), self.plan)

    def test_no_logs(self):
        seen = []
        connect = sqlite3.connect

        def monitored(*args, **kw):
            db = connect(*args, **kw)
            db.set_trace_callback(seen.append)
            return db

        with patch.object(sqlite3, "connect", monitored):
            receipt = yes(self.store, self.plan)
            yes(self.store, plan("other-op"))
            self.assertEqual(self.store.load(OP, receipt, check=permit), self.plan)
            with self.assertRaises(PreparedError) as error:
                yes(self.store, TransferPlan(SCOPE, OP, (item(),)))
        self.assertTrue(any("INSERT" in stmt.upper() for stmt in seen))
        for value in (seen, receipt, self.store, error.exception, self.plan, list(self.root.iterdir())):
            no_trace(value)
        no_trace((self.root / "catalog.sqlite").read_bytes())
        self.assertTrue(any(MARK.encode() in path.read_bytes() for path in private_files(self.root)))
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(self.root.stat().st_mode) & 0o077, 0)
            for p in self.root.iterdir():
                self.assertEqual(stat.S_IMODE(p.stat().st_mode) & 0o077, 0)

    def test_foreign_store_and_scope(self):
        other = PreparedStore.create(self.root.parent / "other", SCOPE)
        one = yes(self.store, self.plan)
        two = yes(other, self.plan)
        self.assertNotEqual(one.store_id, two.store_id)
        with self.assertRaises(PreparedError):
            other.load(OP, one, check=permit)
        with self.assertRaises(PreparedError):
            self.store.load(OP, two, check=permit)
        with self.assertRaises(PreparedError):
            PreparedStore.open(self.root, SCOPE, expected_store_id=other.store_id)
        for prop in fields(SCOPE):
            changed = replace(SCOPE, **{prop.name: "other"})
            with self.assertRaises(PreparedError):
                PreparedStore.open(self.root, changed, expected_store_id=one.store_id)
            with self.assertRaises(PreparedError):
                yes(self.store, TransferPlan(changed, OP, ()))
        self.assertEqual(self.store.lookup(OP, check=permit), one)

    def test_stale_handle_and_receipt(self):
        r = yes(self.store, self.plan)
        self.root.rename(self.root.parent / "old")
        replacement = PreparedStore.create(self.root, SCOPE)
        yes(replacement, self.plan)
        with self.assertRaises(PreparedError):
            self.store.lookup(OP, check=permit)
        with self.assertRaises(PreparedError):
            replacement.load(OP, r, check=permit)
        with self.assertRaises(PreparedError):
            yes(self.store, self.plan)

    def test_each_receipt_field(self):
        receipt = yes(self.store, self.plan)
        for f in fields(receipt):
            value = getattr(receipt, f.name)
            new = value + 1 if type(value) is int else ("f" if value[0] != "f" else "0") + value[1:]
            with self.subTest(field=f.name), self.assertRaises(ValueError):
                self.store.load(OP, replace(receipt, **{f.name: new}), check=permit)
        with self.assertRaises(PreparedError):
            self.store.load("unrelated", receipt, check=permit)
        with self.assertRaises(TypeError):
            self.store.load(OP, {}, check=permit)
        self.assertEqual(yes(self.store, self.plan), receipt)

    def test_id_conflicting_data(self):
        receipt = yes(self.store, self.plan)
        before = contents(self.root)
        other = TransferPlan(SCOPE, OP, (item(), item(), item("blank", " \r\n "), item("last", "Астра  ")))
        for alt in (
            other,
            other.omit((Omission(other.parts[1].key, "changed"),)),
            TransferPlan(SCOPE, OP, (replace(item(), source="changed"),)),
            TransferPlan(SCOPE, OP, (replace(item(), text=MARK),)),
        ):
            with self.assertRaises(PreparedError):
                yes(self.store, alt)
        self.assertEqual(contents(self.root), before)
        self.assertEqual(self.store.load(OP, receipt, check=permit), self.plan)

    def test_each_limit_before_effects(self):
        for f in fields(PreparedLimits):
            with self.subTest(limit=f.name):
                store = PreparedStore.create(
                    self.root.parent / f.name, SCOPE, limits=replace(PreparedLimits(), **{f.name: 0})
                )
                before = contents(self.root.parent / f.name)
                with self.assertRaises(QuotaError):
                    yes(store, self.plan)
                self.assertEqual(before, contents(self.root.parent / f.name))
                self.assertIsNone(store.lookup(OP, check=permit))
                with self.assertRaises(ValueError):
                    replace(PreparedLimits(), **{f.name: -1})
                with self.assertRaises(TypeError):
                    replace(PreparedLimits(), **{f.name: False})

    def test_exact_cumulative_limits(self):
        size = yes(self.store, self.plan).octets
        for key, bound in (("max_plans", 1), ("max_materials", 4), ("max_parts", 3), ("max_bytes", size)):
            with self.subTest(bound=key):
                path = self.root.parent / key
                tiny = PreparedStore.create(path, SCOPE, limits=replace(PreparedLimits(), **{key: bound}))
                first = yes(tiny, self.plan)
                self.assertEqual(first.octets, size)
                before = contents(path)
                with self.assertRaises(QuotaError):
                    yes(tiny, plan("new"))
                self.assertEqual(yes(tiny, self.plan), first)
                self.assertEqual(contents(path), before)

    def test_busy_and_reopen(self):
        with closing(sqlite3.connect(self.root / "catalog.sqlite", timeout=0)) as owner:
            owner.execute("BEGIN IMMEDIATE")
            with self.assertRaises(sqlite3.OperationalError):
                yes(self.reopen(), self.plan)
            self.assertTrue(owner.in_transaction)
            with (
                closing(sqlite3.connect(self.root / "catalog.sqlite", timeout=0)) as rival,
                self.assertRaises(sqlite3.OperationalError),
            ):
                rival.execute("BEGIN IMMEDIATE")
            self.assertEqual(private_files(self.root), [])
            owner.rollback()
        self.assertEqual(yes(self.reopen(), self.plan).revision, 1)

    def test_file_error_and_exact_retry(self):
        with patch.object(frames, "put", interrupt(frames.put)), self.assertRaises(OSError):
            yes(self.store, self.plan)
        self.assertEqual(len(private_files(self.root)), 1)
        before = contents(self.root)
        with self.assertRaises(PreparedError):
            self.reopen().lookup(OP, check=permit)
        with self.assertRaises(PreparedError):
            yes(self.store, plan("unrelated"))
        with self.assertRaises(PreparedError):
            yes(self.store, TransferPlan(SCOPE, OP, ()))
        self.assertEqual(before, contents(self.root))
        p = private_files(self.root)[0]
        stamp = p.stat().st_mtime_ns
        r = yes(self.reopen(), self.plan)
        self.assertEqual(r.revision, 1)
        self.assertEqual(p.stat().st_mtime_ns, stamp)

    def test_partial_file(self):
        def interrupted(stream, tail):
            stream.write(tail[:41])
            raise OSError("synthetic short file")

        with patch.object(frames, "append", interrupted), self.assertRaises(OSError):
            yes(self.store, self.plan)
        path = private_files(self.root)[0]
        prefix = path.read_bytes()
        self.assertEqual(len(prefix), 41)
        receipt = yes(self.reopen(), self.plan)
        self.assertTrue(path.read_bytes().startswith(prefix))
        self.assertEqual(self.store.load(OP, receipt, check=permit), self.plan)

    def test_unrelated_file_not_adopted(self):
        extra = self.root / "other.frame"
        extra.write_bytes(b"untouched")
        with self.assertRaises(PreparedError):
            yes(self.store, self.plan)
        self.assertEqual(extra.read_bytes(), b"untouched")
        self.assertEqual(private_files(self.root), [extra])

    def test_changed_uncommitted_prefix(self):
        with patch.object(frames, "put", interrupt(frames.put)), self.assertRaises(OSError):
            yes(self.store, self.plan)
        p = private_files(self.root)[0]
        p.write_bytes(b"not the approved beginning")
        before = contents(self.root)
        with self.assertRaises(PreparedError):
            yes(self.store, self.plan)
        self.assertEqual(before, contents(self.root))

    def test_no_repair_of_missing_confirmed_data(self):
        receipt = yes(self.store, self.plan)
        p = private_files(self.root)[0]
        p.rename(self.root.parent / "preserved")
        with self.assertRaises(PreparedError):
            yes(self.store, self.plan)
        with self.assertRaises(PreparedError):
            self.store.lookup(OP, check=permit)
        with self.assertRaises(PreparedError):
            self.store.load(OP, receipt, check=permit)
        self.assertFalse(p.exists())

    def test_damaged_length_or_contents(self):
        r = yes(self.store, self.plan)
        path = private_files(self.root)[0]
        b = path.read_bytes()
        for bad in (b[:-1], bytes([b[0] ^ 1]) + b[1:], b + b"extra"):
            path.write_bytes(bad)
            with self.assertRaises(PreparedError):
                self.store.lookup(OP, check=permit)
            with self.assertRaises(PreparedError):
                self.store.load(OP, r, check=permit)
            with self.assertRaises(PreparedError):
                yes(self.store, self.plan)
            self.assertEqual(path.read_bytes(), bad)

    def test_wrong_schema_or_row(self):
        r = yes(self.store, self.plan)
        with closing(sqlite3.connect(self.root / "catalog.sqlite")) as db, db:
            db.execute("UPDATE prepared SET parts=parts+1")
        with self.assertRaises(PreparedError):
            self.store.load(OP, r, check=permit)
        with closing(sqlite3.connect(self.root / "catalog.sqlite")) as db, db:
            db.execute("PRAGMA user_version=9")
        with self.assertRaises(PreparedError):
            self.reopen()

    def test_invalid_inputs(self):
        with self.assertRaises(TypeError):
            yes(self.store, "not a plan")
        with self.assertRaises(TypeError):
            self.store.lookup(b"op", check=permit)
        with self.assertRaises(ValueError):
            self.store.lookup(" ", check=permit)
        with self.assertRaises(ValueError):
            PreparedStore.create(":memory:", SCOPE)
        with self.assertRaises(FileExistsError):
            PreparedStore.create(self.root, SCOPE)
        with self.assertRaises((PreparedError, FileNotFoundError)):
            PreparedStore.open(self.root.parent / "missing", SCOPE, expected_store_id=self.store.store_id)
        self.assertEqual(private_files(self.root), [])

    @unittest.skipUnless(os.name == "posix", "POSIX links")
    def test_linked_material_refused(self):
        receipt = yes(self.store, self.plan)
        p = private_files(self.root)[0]
        alias = self.root.parent / "alias"
        p.rename(alias)
        p.symlink_to(alias)
        with self.assertRaises(PreparedError):
            self.store.load(OP, receipt, check=permit)
        self.assertNotEqual(alias.stat().st_size, 0)

    def test_fresh_process_before_and_after_commit(self):
        parent = Path(nexus_f04.__file__).resolve().parents[1]
        script = """
import sys,os
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,sys.argv[1])
sys.path.insert(0,sys.argv[2])
from test_f04_prepared import SCOPE,OP,plan,permit,yes,frames,PreparedStore
store=PreparedStore.open(Path(sys.argv[3]),SCOPE,expected_store_id=sys.argv[4])
if sys.argv[5]=='interrupted':
    put=frames.put
    def crash(*args,**kw):
        put(*args,**kw)
        os._exit(79)
    with patch.object(frames,"put",crash):
        yes(store,plan())
if sys.argv[5]=='confirmed':
    yes(store,plan())
    os._exit(78)
r=store.lookup(OP,check=permit)
print(store.load(OP,r,check=permit).digest)
"""

        def child(phase, code):
            p = subprocess.run(
                [
                    sys.executable,
                    "-IBS",
                    "-c",
                    script,
                    str(parent),
                    str(Path(__file__).parent.resolve()),
                    str(self.root),
                    self.store.store_id,
                    phase,
                ],
                capture_output=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(p.returncode, code, p.stderr[-1024:])
            return p.stdout.decode().strip()

        yes(self.store, plan("previous"))
        child("interrupted", 79)
        journal = self.root / "catalog.sqlite-journal"
        self.assertTrue(journal.is_file())
        no_trace(journal.read_bytes())
        self.assertNotEqual(journal.stat().st_size, 0)
        with self.assertRaises(PreparedError):
            self.reopen().lookup(OP, check=permit)
        child("confirmed", 78)
        self.assertEqual(child("lookup", 0), self.plan.digest)
        self.assertEqual(yes(self.reopen(), self.plan).revision, 2)

    def test_inconsistent_plan_never_leaves_file(self):
        # A caller accidentally paired a fresh body with another stored plan digest.
        bad = plan()
        object.__setattr__(bad, "digest", "0" * 64)
        before = contents(self.root)
        with self.assertRaises(PreparedError):
            yes(self.store, bad)
        self.assertEqual(contents(self.root), before)
        self.assertEqual(yes(self.store, self.plan).revision, 1)

    def test_readback_before_confirmation(self):
        original = frames.append

        def damaged(stream, tail):
            original(stream, b"?" + bytes(tail[1:]))

        with patch.object(frames, "append", damaged), self.assertRaises(PreparedError):
            yes(self.store, self.plan)
        with self.assertRaises(PreparedError):
            self.reopen().lookup(OP, check=permit)
        with self.assertRaises(PreparedError):
            yes(self.store, self.plan)

    def test_multiple_pending_files_fail_closed(self):
        with patch.object(frames, "put", interrupt(frames.put)), self.assertRaises(OSError):
            yes(self.store, self.plan)
        second = self.root / ("f" * 64 + "-" + "f" * 64 + ".frame")
        second.write_bytes(b"untouched")
        before = contents(self.root)
        with self.assertRaises(PreparedError):
            yes(self.store, self.plan)
        self.assertEqual(contents(self.root), before)

    def test_sync_failure_does_not_confirm(self):
        with patch.object(frames, "sync_dir", side_effect=OSError("test fsync")), self.assertRaises(OSError):
            yes(self.store, self.plan)
        with self.assertRaises(PreparedError):
            self.reopen().lookup(OP, check=permit)
        self.assertEqual(yes(self.reopen(), self.plan).revision, 1)


if __name__ == "__main__":
    unittest.main()
