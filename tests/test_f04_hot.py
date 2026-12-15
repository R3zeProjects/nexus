"""F04 S05: isolated document API, current binding, budgets and recovery on disposable files."""

import errno
import hashlib
import math
import random
import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from nexus_f04.archive import ArchiveFormatError, ArchiveMismatch, ColdArchive
from nexus_f04.documents import Key, Material, Page, ReferenceMismatch, Snapshot
from nexus_f04.hot import Candidate, Coverage, Entry, Hit, HotView, Window


def grant(_):
    return True


def make(text="alpha", *, doc="paper", owner="a", source="doc:A", version=1, ns="ns"):
    return Material(Key(ns, owner, doc, version), source, text)


LEFT = make()
RIGHT = make(owner="b", source="doc:B")
NEXT = make(doc="appendix", text="longer")


def insert(archive, *materials, name="first"):
    snapshot = Snapshot(materials)
    receipt = archive.write(name, snapshot, retain=True)
    return archive.load(receipt, allowed=True)


def change(path, sql, args=()):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(sql, args)


@contextmanager
def injected(cls):
    original = sqlite3.connect

    def custom(*args, **kwargs):
        return original(*args, **kwargs, factory=cls)

    with patch("sqlite3.connect", side_effect=custom):
        yield


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class HotChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="S05 # ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cold_file = self.root / "архив ? # %.sqlite"
        self.path = self.root / "hot ? # %.sqlite"
        self.cold = ColdArchive.create(self.cold_file, "ns")
        self.base = insert(self.cold, LEFT, RIGHT, NEXT)
        a, b, c = self.base.references
        self.a, self.b, self.c = Window(a, 0, 5), Window(b, 0, 5), Window(c, 0, 6)

    def create(self, **kw):
        view = HotView.create(self.path, self.cold, **kw)
        self.addCleanup(view.close)
        return view

    def reopen(self, **kw):
        view = HotView.open(self.path, ColdArchive.open(self.cold_file, "ns"), **kw)
        self.addCleanup(view.close)
        return view

    @staticmethod
    def push(view, window, rev=1, priority=2):
        return view.promote(window, check=grant, retain=True, rev=rev, priority=priority)

    @staticmethod
    def get(view, *windows, **kw):
        return view.select(tuple(Candidate(w) for w in windows), check=grant, **kw)

    def peek(self, view, *windows):
        return self.get(view, *windows, touch=False)

    def test_H01_public_api_and_disk(self):
        before = digest(self.cold_file)
        with self.create(capacity=3) as view:
            self.assertEqual(view.capacity, 3)
            self.assertEqual(self.get(view).outcomes, ())
            self.assertEqual(self.get(view, self.a).outcomes, ("miss",))
            entry = self.push(view, self.a, 7)
            self.assertIs(type(entry), Entry)
            result = view.select((Candidate(self.a, 0.125),), check=grant, rev=12)
            self.assertIs(type(result), Coverage)
            self.assertEqual(result.outcomes, ("hit",))
            (hit,) = result.hits
            self.assertIs(type(hit), Hit)
            self.assertEqual(
                (hit.position, hit.window, hit.record_id, hit.source, hit.doc_id),
                (0, self.a, entry.record_id, "doc:A", "paper"),
            )
            self.assertEqual(
                (hit.score, hit.priority, hit.hits, hit.created_rev, hit.last_hit_rev), (0.125, 2, 2, 7, 12)
            )
            self.assertEqual(hit.excerpt, "alpha")
        reopened = self.reopen()
        self.assertEqual(reopened.capacity, 3)
        self.assertEqual(reopened.select((Candidate(self.a, 0.125),), check=grant, touch=False), result)
        self.assertEqual(before, digest(self.cold_file))
        self.assertNotIn(b"alpha", self.path.read_bytes())

    def test_H02_same_text_separate_owners(self):
        with self.create() as view:
            a = self.push(view, self.a, rev=1, priority=3)
            b = self.push(view, self.b, rev=2, priority=4)
            self.assertNotEqual(a.record_id, b.record_id)
            before = self.peek(view, self.a, self.b)
            self.assertEqual(
                [(h.source, h.created_rev, h.excerpt) for h in before.hits],
                [("doc:A", 1, "alpha"), ("doc:B", 2, "alpha")],
            )
            self.assertEqual(before.covered_chars, 10)
        self.assertEqual(self.peek(self.reopen(), self.a, self.b), before)

    def test_H03_idempotent_identity_not_hit(self):
        view = self.create()
        a = self.push(view, self.a, 8, 3)
        b = self.push(view, self.a, 6, 1)
        c = self.push(view, self.a, 10, 4)
        self.assertEqual(a.record_id, b.record_id)
        self.assertEqual((b.hits, b.created_rev, b.last_hit_rev, b.priority), (2, 8, 8, 3))
        self.assertEqual((c.hits, c.created_rev, c.last_hit_rev, c.priority), (3, 8, 10, 4))
        (d,) = self.get(view, self.a).hits
        self.assertEqual((d.hits, d.created_rev, d.last_hit_rev, d.priority), (4, 8, 10, 4))

    def test_H04_low_candidate_cannot_overfill(self):
        view = self.create(capacity=1)
        a = self.push(view, self.a, 1, 4)
        self.assertIsNone(self.push(view, self.b, 2, 1))
        self.assertEqual(self.peek(self.reopen(), self.a, self.b).outcomes, ("hit", "miss"))
        self.push(view, self.c, 3, 5)
        self.assertEqual(self.peek(view, self.a, self.c).outcomes, ("miss", "hit"))
        self.assertEqual(self.cold.read(self.a.reference, allowed=True), "alpha")
        self.assertGreater(self.push(view, self.a, 4, 6).record_id, a.record_id)

    def test_H05_eviction_tuple(self):
        view = self.create(capacity=2)
        self.push(view, self.a)
        self.push(view, self.b)
        self.push(view, self.c)
        self.assertEqual(self.peek(view, self.a, self.b, self.c).outcomes, ("miss", "hit", "hit"))
        self.get(view, self.b)
        self.push(view, self.a, 11)
        self.assertEqual(self.peek(view, self.a, self.b, self.c).outcomes, ("hit", "hit", "miss"))
        self.assertIsNone(self.push(view, self.c, 7))
        self.assertEqual(self.peek(self.reopen(), self.a, self.b).outcomes, ("hit", "hit"))

    def test_H06_order_scores_budget_and_duplicates(self):
        view = self.create()
        self.push(view, self.a)
        self.push(view, self.c)
        results = view.select(
            (Candidate(self.b, 1), Candidate(self.c, 9), Candidate(self.a, 2), Candidate(self.a, -8)),
            max_chars=11,
            check=grant,
        )
        self.assertEqual(results.outcomes, ("miss", "hit", "hit", "budget"))
        self.assertEqual([(x.score, x.position) for x in results.hits], [(9, 1), (2, 2)])
        again = self.get(view, self.c, self.a, self.a, max_chars=5)
        self.assertEqual(again.outcomes, ("budget", "hit", "budget"))
        both = self.get(view, self.a, self.a)
        self.assertEqual([x.hits for x in both.hits], [4, 4])
        self.assertEqual((both.requested_chars, both.covered_chars, both.used_chars), (5, 5, 10))
        self.assertEqual(self.peek(view, self.c).hits[0].hits, 2)

    def test_H07_union_coverage_is_not_sum(self):
        view = self.create()
        a, b, c = (Window(self.a.reference, *coords) for coords in ((0, 3), (2, 4), (3, 5)))
        self.push(view, a)
        self.push(view, b)
        report = self.get(view, b, c, a, b)
        self.assertEqual(report.outcomes, ("hit", "miss", "hit", "hit"))
        self.assertEqual((report.requested_chars, report.covered_chars, report.used_chars), (5, 4, 7))
        self.assertEqual([x.position for x in report.hits], [0, 2, 3])

    def test_H08_exact_coordinates_with_repeats(self):
        view = self.create()
        body = "Эхо.\r\nЭхо.\r\n🍎 "
        snap = insert(self.cold, make(body, doc="two"), name="two")
        (ref,) = snap.references
        page = Page(snap, ref, 6, 0)
        windows = tuple(Window(c.reference, c.start, c.end) for c in page.citations)
        entries = [self.push(view, w) for w in windows]
        self.assertEqual(len({e.record_id for e in entries}), 3)
        hits = self.peek(view, *windows).hits
        self.assertEqual("".join(h.excerpt for h in hits), body)
        self.assertEqual(hits[0].excerpt, hits[1].excerpt)
        self.assertNotEqual(hits[0].window, hits[1].window)

    def test_H09_bytes_unicode_and_nul(self):
        view = self.create()
        text = " \x00a\u0301🧊ß\t"
        (ref,) = insert(self.cold, make(text, doc="special"), name="special").references
        w = Window(ref, 0, len(text))
        self.push(view, w)
        size = len(text.encode("utf-8"))
        exact = self.get(view, w, max_chars=len(text), max_bytes=size)
        self.assertEqual((exact.used_chars, exact.used_bytes, exact.hits[0].excerpt), (len(text), size, text))
        for kw in ({"max_chars": len(text) - 1}, {"max_bytes": size - 1}, {"max_chars": 0}, {"max_bytes": 0}):
            self.assertEqual(self.get(view, w, **kw).outcomes, ("budget",))
        self.assertEqual(self.peek(self.reopen(), w).hits[0].hits, 2)

    def test_H10_anchors(self):
        view = self.create()
        ref = self.c.reference
        for anchor, size, expected in ((0, 3, (0, 3)), (3, 3, (2, 5)), (5, 3, (3, 6)), (1, 9, (0, 6))):
            self.assertEqual(view.window(ref, anchor, max_chars=size, check=grant), Window(ref, *expected))
        for bad in (-1, 6, 7):
            self.assertRaises(ValueError, view.window, ref, bad, check=grant)
        for size in (0, 4097, -1):
            self.assertRaises(ValueError, view.window, ref, 1, max_chars=size, check=grant)
        self.assertRaises(TypeError, view.window, ref, True, check=grant)
        self.assertRaises(TypeError, view.window, ref, 1, max_chars=False, check=grant)
        (empty,) = insert(self.cold, make("", doc="empty"), name="empty").references
        self.assertRaises(ValueError, view.window, empty, 0, check=grant)

    def test_H11_ranges(self):
        view = self.create()
        for start, end in ((0, 0), (1, 0), (-1, 2), (0, 4097), (0, 2**31)):
            self.assertRaises(ValueError, Window, self.a.reference, start, end)
        self.assertRaises(TypeError, Window, self.a.reference, 0, True)
        self.assertRaises(TypeError, Window, self.a.reference.key, 0, 1)
        long = Window(self.a.reference, 0, 6)
        self.assertRaises(ReferenceMismatch, self.push, view, long)
        self.assertRaises(ReferenceMismatch, self.get, view, long)
        self.assertIsNotNone(self.push(view, self.a))

    def test_H12_check_before_and_after(self):
        view = self.create()
        for check in (None, lambda _: False):
            self.assertRaises(PermissionError, view.promote, self.a, retain=True, check=check)
            self.assertRaises(PermissionError, view.select, (Candidate(self.a),), check=check)
            self.assertRaises(PermissionError, view.window, self.a.reference, 0, check=check)
        self.assertRaises(TypeError, view.select, (Candidate(self.a),), check=True)
        self.assertRaises(TypeError, view.promote, self.a, retain=True, check=lambda _: 1)
        self.assertRaises(PermissionError, view.promote, self.a, check=grant)
        self.assertRaises(TypeError, view.promote, self.a, check=grant, retain=1)
        self.assertEqual(self.get(view, self.a).outcomes, ("miss",))

        def revoked():
            answer = iter((True, False))
            return lambda _: next(answer)

        self.assertRaises(PermissionError, view.promote, self.a, retain=True, check=revoked())
        self.assertRaises(PermissionError, view.window, self.a.reference, 0, check=revoked())
        self.assertEqual(self.get(view, self.a).outcomes, ("miss",))
        self.push(view, self.a)
        self.assertRaises(PermissionError, view.select, (Candidate(self.a),), check=revoked())
        self.assertEqual(self.peek(self.reopen(), self.a).hits[0].hits, 1)

    def test_H13_no_partial_or_cached_rights(self):
        view = self.create()
        self.push(view, self.a)
        self.push(view, self.b)
        before = self.peek(view, self.a, self.b)
        calls = []

        def check(ref):
            calls.append(ref)
            return len(calls) != 4

        self.assertRaises(PermissionError, view.select, (Candidate(self.a), Candidate(self.b)), check=check)
        self.assertEqual(calls, [self.a.reference, self.b.reference] * 2)
        self.assertEqual(self.peek(view, self.a, self.b), before)

        def broken(_):
            raise OSError("permission service unavailable")

        self.assertRaises(OSError, view.promote, self.a, check=broken, retain=True)
        self.assertEqual(before, self.peek(view, self.a, self.b))
        self.assertEqual(before, self.peek(self.reopen(), self.a, self.b))

    def test_H14_new_version_invalidates_without_hiding_other_owner(self):
        view = self.create(capacity=2)
        self.push(view, self.a, priority=99)
        self.push(view, self.b, priority=99)
        self.get(view, self.a)
        (new,) = insert(self.cold, make(version=9), name="later").references
        (old,) = insert(self.cold, make(version=7), name="other").references
        for bad in (self.a, Window(old, 0, 5)):
            self.assertRaises(ReferenceMismatch, self.peek, view, bad)
            self.assertRaises(ReferenceMismatch, self.push, view, bad)
            self.assertRaises(ReferenceMismatch, view.window, bad.reference, 0, check=grant)
        self.assertEqual(self.cold.read(self.a.reference, allowed=True), "alpha")
        current = Window(new, 0, 5)
        self.assertIsNotNone(self.push(view, current, priority=-1))
        self.assertEqual(self.peek(self.reopen(), self.b, current).outcomes, ("hit", "hit"))

    def test_H15_unknown_scope_and_source(self):
        view = self.create()
        self.push(view, self.a)
        ref = self.a.reference
        bad_refs = (
            replace(ref, key=replace(ref.key, namespace="other")),
            replace(ref, key=replace(ref.key, owner="other")),
            replace(ref, sha256="0" * 64),
            replace(ref, source="other"),
            replace(ref, key=replace(ref.key, doc_id="other")),
        )
        for bad in bad_refs:
            wrong = Window(bad, 0, 5)
            self.assertRaises(ReferenceMismatch, self.push, view, wrong)
            self.assertRaises(ReferenceMismatch, self.peek, view, wrong)
        self.assertEqual(self.peek(view, self.a).hits[0].hits, 1)

    def test_H16_two_handles_eviction_and_no_resurrection(self):
        view = self.create(capacity=1)
        other = self.reopen()
        self.push(view, self.a)
        self.assertEqual(self.peek(other, self.a).outcomes, ("hit",))
        self.push(other, self.b, rev=10)
        self.assertEqual(self.peek(view, self.a).outcomes, ("miss",))
        self.assertEqual(
            self.peek(view, self.b).hits[0].record_id, self.peek(other, self.b).hits[0].record_id
        )

    def test_H17_paths_and_foreign_generation(self):
        view = self.create()
        self.push(view, self.a)
        self.assertRaises(FileExistsError, self.create)
        self.assertRaises(ArchiveFormatError, HotView.open, self.cold_file, self.cold)
        self.assertRaises(ArchiveMismatch, HotView.open, self.path, ColdArchive.open(self.cold_file, "other"))
        other = ColdArchive.create(self.root / "another", "ns")
        insert(other, LEFT)
        self.assertRaises(ArchiveMismatch, HotView.open, self.path, other)
        self.assertRaises(FileNotFoundError, HotView.open, self.root / "absent", self.cold)
        for name in (":memory:", "file:abc", ""):
            self.assertRaises(ValueError, HotView.create, name, self.cold)
        self.assertEqual(self.peek(view, self.a).outcomes, ("hit",))

    def test_H18_file_replacement(self):
        view = self.create()
        self.push(view, self.a)
        other = self.root / "alt"
        with HotView.create(other, self.cold):
            pass
        other.replace(self.path)
        self.assertRaises(ArchiveMismatch, self.peek, view, self.a)
        again = self.reopen()
        self.push(again, self.a)
        swapped = ColdArchive.create(other, "ns")
        insert(swapped, LEFT)
        other.replace(self.cold_file)
        self.assertRaises(ArchiveMismatch, self.peek, again, self.a)

    def test_H19_corrupt_metadata_and_cold(self):
        view = self.create()
        self.push(view, self.a)
        change(self.path, "UPDATE hot_entries SET hits=9")
        self.assertRaises(ArchiveFormatError, self.get, view, self.a)
        self.assertRaises(ArchiveFormatError, self.reopen)
        # Separate, valid view; a warm excerpt must not hide a changed cold body.
        self.path = self.root / "new"
        view = self.create()
        self.push(view, self.a)
        change(
            self.cold_file, "UPDATE f04_bodies SET body=? WHERE digest=?", (b"alphX", self.a.reference.sha256)
        )
        self.assertRaises(ArchiveFormatError, self.peek, view, self.a)

    def test_H20_counter_overflow_and_types(self):
        view = self.create()
        self.push(view, self.a, rev=2**63 - 1)
        for rev in (-1, 2**63):
            self.assertRaises(ValueError, self.push, view, self.a, rev)
            self.assertRaises(ValueError, self.get, view, self.a, rev=rev)
        self.assertRaises(TypeError, self.push, view, self.a, True)
        for number in (float("inf"), float("nan"), 10**400, -1000001):
            self.assertRaises(ValueError, Candidate, self.a, number)
            self.assertRaises(ValueError, self.push, view, self.a, 3, number)
        for invalid in ("1", True, None):
            self.assertRaises(TypeError, Candidate, self.a, invalid)
            self.assertRaises(TypeError, self.push, view, self.a, 1, invalid)
        self.assertRaises(TypeError, self.get, view, self.a, touch=1)
        self.assertRaises(TypeError, view.select, [Candidate(self.a)], check=grant)
        self.assertRaises(TypeError, view.select, (self.a,), check=grant)
        self.assertRaises(TypeError, self.get, view, self.a, max_chars=True)
        for kw in ({"max_chars": -1}, {"max_bytes": -1}, {"max_chars": 1048577}, {"max_bytes": 4194305}):
            self.assertRaises(ValueError, self.get, view, self.a, **kw)
        self.assertRaises(ValueError, view.select, (Candidate(self.a),) * 257, check=grant)
        self.assertEqual(self.peek(view, self.a).hits[0].hits, 1)

    def test_H21_open_limits_and_close(self):
        for cap in (0, -1, 257):
            self.assertRaises(ValueError, self.create, capacity=cap)
        self.assertRaises(TypeError, self.create, capacity=True)
        self.assertRaises(TypeError, self.create, timeout_ms=True)
        self.assertRaises(ValueError, self.create, timeout_ms=60_001)
        self.assertRaises(TypeError, HotView.create, self.path, object())
        self.assertFalse(self.path.exists())
        view = self.create(capacity=256)
        view.close()
        view.close()
        self.assertRaises(RuntimeError, self.get, view, self.a)
        self.assertRaises(RuntimeError, self.push, view, self.a)

    def test_H22_reentrancy(self):
        view = self.create()
        self.push(view, self.a)
        self.assertRaises(RuntimeError, view.select, (Candidate(self.a),), check=lambda _: view.close())
        self.assertRaises(
            RuntimeError, view.select, (Candidate(self.a),), check=lambda _: self.get(view, self.a)
        )
        self.assertEqual(self.peek(view, self.a).hits[0].hits, 1)

    def test_H23_writer_busy_retry(self):
        view = self.create(timeout_ms=0)
        self.push(view, self.a)
        with closing(sqlite3.connect(self.path, isolation_level=None)) as other:
            other.execute("BEGIN IMMEDIATE")
            self.assertRaises(sqlite3.OperationalError, self.get, view, self.a)
            self.assertEqual(self.peek(view, self.a).hits[0].hits, 1)
            other.rollback()
        self.assertEqual(self.get(view, self.a).hits[0].hits, 2)

    def test_H24_rollback_and_retry(self):
        class Failure(sqlite3.Connection):
            def commit(self):
                if self.total_changes:
                    raise OSError(errno.EIO, "simulated commit failure")
                super().commit()

        view = self.create(capacity=1)
        self.push(view, self.a)
        before = self.peek(view, self.a, self.b)
        with injected(Failure):
            self.assertRaises(OSError, self.push, view, self.b, 2)
            self.assertRaises(OSError, self.get, view, self.a)
        self.assertEqual(self.peek(view, self.a, self.b), before)
        self.assertEqual(self.peek(self.reopen(), self.a, self.b), before)
        self.assertIsNotNone(self.push(view, self.b, 2))

    def test_H25_concurrent_hits(self):
        view = self.create()
        self.push(view, self.a)
        readers = [view, view, view, self.reopen(), self.reopen(), self.reopen()]
        barrier = threading.Barrier(len(readers))

        def worker(reader):
            barrier.wait(timeout=10)
            return self.get(reader, self.a).hits[0].hits

        with ThreadPoolExecutor(len(readers)) as pool:
            self.assertEqual(sorted(pool.map(worker, readers)), list(range(2, 8)))
        self.assertEqual(self.peek(self.reopen(), self.a).hits[0].hits, 7)

    def test_H26_warm_hits_do_not_fetch_the_body_until_cold_commit(self):
        view = self.create()
        self.push(view, self.a)
        import nexus_f04._archive_records as records

        with patch.object(records, "read", wraps=records.read) as read:
            self.get(view, self.a)
            self.get(view, self.a, self.b)
            self.assertEqual(read.call_count, 0)
            insert(self.cold, make(doc="new"), name="second")
            self.get(view, self.a, self.a)
            self.assertEqual(read.call_count, 1)
            self.get(view, self.a)
            self.assertEqual(read.call_count, 1)

    def test_H27_edges_256_slots_and_4096_points(self):
        view = self.create(capacity=256)
        text = "🧊" * 4096
        (ref,) = insert(self.cold, make(text, doc="boundary"), name="boundary").references
        w = Window(ref, 0, 4096)
        self.push(view, w)
        result = self.get(view, *(w,) * 256, max_chars=1048576, max_bytes=4194304)
        self.assertEqual(
            (len(result.hits), result.covered_chars, result.used_chars, result.used_bytes),
            (256, 4096, 1048576, 4194304),
        )
        self.assertEqual(result.hits[-1].hits, 2)
        self.assertEqual(len(self.get(view, *(w,) * 256, max_chars=1048576, max_bytes=4194303).hits), 255)

    def test_H28_no_body_in_repr(self):
        view = self.create()
        e = self.push(view, self.a)
        result = self.get(view, self.a)
        for obj in (e, result, result.hits[0], self.a, Candidate(self.a)):
            for secret in ("alpha", "doc:A", "paper"):
                self.assertNotIn(secret, repr(obj))

    def test_H29_repeat_against_external_slot_model(self):
        view = self.create(capacity=4)
        windows = tuple(Window(self.a.reference, i, j) for i in range(5) for j in range(i + 1, 6))
        rng = random.Random(20261215)
        serial, state = 0, {}
        for step in range(120):
            win = rng.choice(windows)
            value = rng.uniform(-3, 6)
            if step % 3:
                e = self.push(view, win, step, value)
                if win in state:
                    key, p, count, first, _ = state[win]
                    state[win] = (key, max(p, value), count + 1, first, step)
                else:
                    state[win] = (serial + 1, value, 1, step, step)
                    if len(state) > 4:
                        dead = min(
                            state,
                            key=lambda x: (
                                state[x][1] + 0.3 * math.log(1 + state[x][2]),
                                state[x][4],
                                state[x][0],
                            ),
                        )
                        del state[dead]
                    serial += win in state
                self.assertEqual(e is not None, win in state)
            else:
                self.get(view, win, rev=step)
                if win in state:
                    key, p, count, first, _ = state[win]
                    state[win] = (key, p, count + 1, first, step)
            if step % 7 == 0:
                view.close()
                view = self.reopen()
            actual = {
                h.window: (h.record_id, h.priority, h.hits, h.created_rev, h.last_hit_rev)
                for h in self.peek(view, *windows).hits
            }
            self.assertEqual(actual, state)

    def test_H31_no_stale_body_read(self):
        import nexus_f04._archive_records as records

        view = self.create()
        self.push(view, self.a)
        insert(self.cold, make(version=3), name="later")
        with patch.object(records, "read", wraps=records.read) as read:
            self.assertRaises(ReferenceMismatch, view.window, self.a.reference, 0, check=grant)
            self.assertRaises(ReferenceMismatch, self.push, view, self.a)
            self.assertRaises(ReferenceMismatch, self.peek, view, self.a)
            self.assertEqual(read.call_count, 0)

    def test_H32_binding_rejected_even_for_equal_bodies(self):
        view = self.create()
        foreign = ColdArchive.create(self.root / "other", "ns")
        insert(foreign, LEFT)
        self.push(view, self.a)
        self.assertRaises(ArchiveMismatch, HotView, view._index, foreign)
        self.assertEqual(self.peek(view, self.a).hits[0].hits, 1)

    def test_H33_exact_delivery_from_s03_plan(self):
        from nexus_f04.batch import Profile, prepare_document

        body = " A🙂\r\n" * 7
        snap = insert(self.cold, make(body, doc="repeat"), name="sample")
        (ref,) = snap.references
        plan = prepare_document(snap, ref, Profile(8, 2, True))
        view = self.create()
        windows = tuple(Window(p.reference, p.span.start, p.span.end) for p in plan.parts)
        for w in windows:
            self.push(view, w)
        final = self.peek(self.reopen(), *windows)
        self.assertEqual(final.requested_chars, final.covered_chars)
        self.assertEqual(final.covered_chars, len(body))
        self.assertGreater(final.used_chars, len(body))
        self.assertEqual(tuple(h.excerpt for h in final.hits), tuple(p.text for p in plan.parts))
        self.assertEqual(
            "".join(h.excerpt[p.span.overlap :] for h, p in zip(final.hits, plan.parts, strict=True)), body
        )

    def test_H34_full_disk_keeps_resident(self):
        class Full(sqlite3.Connection):
            def execute(self, sql, *args, **kwargs):
                if sql == "BEGIN IMMEDIATE":
                    super().execute("PRAGMA max_page_count=1").fetchone()
                return super().execute(sql, *args, **kwargs)

        (long_ref,) = insert(
            self.cold, make(doc="d" * 1024, owner="o" * 1024, source="s" * 4096), name="big"
        ).references
        b = Window(long_ref, 0, 5)
        view = self.create(capacity=1)
        self.push(view, self.a)
        before = self.peek(view, self.a, b)
        with injected(Full), self.assertRaises(sqlite3.OperationalError) as caught:
            self.push(view, b, priority=10)
        self.assertIn("full", str(caught.exception).lower())
        self.assertEqual(self.peek(self.reopen(), self.a, b), before)
        self.assertIsNotNone(self.push(view, b, priority=10))
        self.assertEqual(self.peek(self.reopen(), self.a, b).outcomes, ("miss", "hit"))

    def test_H35_anchor_after_hot_file_replacement(self):
        view = self.create()
        self.assertEqual(view.window(self.a.reference, 1, check=grant), self.a)
        replacement = self.root / "different"
        with HotView.create(replacement, self.cold):
            pass
        replacement.replace(self.path)
        self.assertRaises(ArchiveMismatch, view.window, self.a.reference, 1, check=grant)


if __name__ == "__main__":
    unittest.main(verbosity=2)
