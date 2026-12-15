"""Public F04 S06: independent pinning, traceability, replay and query budgets."""

import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from nexus_f04.archive import ArchiveMismatch, ColdArchive
from nexus_f04.bounds import QuotaError
from nexus_f04.documents import Key, Material, ReferenceMismatch, Snapshot
from nexus_f04.hot import Candidate, HotView, Window
from nexus_f04.intents import IntentEntry, IntentStore, Origin, Request, looks_like_user_intent


def allow(_):
    return True


def put(archive, doc, text, *, turn=1, version=1, owner="alice", source="user_turn_7"):
    snapshot = Snapshot((Material(Key(archive.namespace, owner, doc, version), source, text),))
    archive.write(f"{owner}:{doc}:{version}", snapshot, retain=True)
    return Origin(snapshot.references[0], turn, "user")


def pin(store, origin, score=2):
    return store.pin(origin, priority=score, retain=True, check=allow)


def auto(store, origin):
    return store.auto_pin(origin, retain=True, check=allow)


class IntentChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="S06 ? # ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "желания % #.sqlite"
        self.cold = ColdArchive.create(self.root / "c.db", "ns")
        self.rule = put(self.cold, "a", "   всегда синий 🌌  ", turn=41)
        self.other = put(self.cold, "b", "I need green", turn=42)
        self.store = IntentStore.create(self.path, self.cold, "alice")

    def reopen(self):
        return IntentStore.open(self.path, ColdArchive.open(self.root / "c.db", "ns"), "alice")

    def test_I01_public_shape_updates_restart(self):
        store = self.store
        self.assertEqual(store.capacity, 256)
        self.assertEqual(store.list(check=allow), [])
        first = pin(store, self.rule)
        self.assertEqual(first, 1)
        self.assertEqual(pin(store, self.rule), first)
        self.assertEqual(pin(store, self.other), 2)
        again = put(self.cold, "c", "всегда синий 🌌", turn=43, source="manual")
        self.assertEqual(pin(store, again, -0.5), first)
        reopened = self.reopen()
        self.assertEqual(reopened.registry_id, store.registry_id)
        self.assertEqual(reopened.list(limit=0, check=allow), [])
        self.assertEqual(reopened.list(limit=1, check=allow), store.list(check=allow)[:1])
        entry, second = reopened.list(check=allow)
        self.assertIs(type(entry), IntentEntry)
        self.assertEqual((entry.intent_id, entry.turn_id, entry.automatic), (2, 42, False))
        self.assertEqual(
            (second.intent_id, second.origin, second.priority, second.text),
            (first, again, -0.5, "всегда синий 🌌"),
        )
        self.assertNotIn(second.text, repr(second))
        for text in (entry.text, second.text):
            self.assertNotIn(text.encode(), self.path.read_bytes())

    def test_I02_delete_clear_and_no_id_reuse(self):
        first = pin(self.store, self.rule)
        self.assertTrue(self.store.remove(first, check=allow))
        self.assertFalse(self.reopen().remove(first, check=allow))
        self.assertGreater(pin(self.store, self.rule), first)
        last = pin(self.store, self.other)
        self.assertEqual(self.store.clear(check=allow), 2)
        self.assertEqual(self.reopen().clear(check=allow), 0)
        self.assertGreater(pin(self.reopen(), self.other), last)

    def test_I03_distinct_owners_and_namespaces(self):
        b = put(self.cold, "a", "   всегда синий 🌌  ", owner="bob")
        second = IntentStore.create(self.root / "bob.db", self.cold, "bob")
        self.assertNotEqual(second.registry_id, self.store.registry_id)
        pin(second, b)
        with self.assertRaises(ArchiveMismatch):
            pin(self.store, b)
        with self.assertRaises(ArchiveMismatch):
            IntentStore.open(self.path, self.cold, "bob")
        other = ColdArchive.open(self.root / "c.db", "other")
        with self.assertRaises(ArchiveMismatch):
            IntentStore.open(self.path, other, "alice")
        with self.assertRaises(ArchiveMismatch):
            pin(self.store, put(other, "a", "всегда синий 🌌"))
        self.assertEqual(self.store.clear(check=allow), 0)
        self.assertEqual(second.list(check=allow)[0].origin, b)

    def test_I04_archive_and_hot_survive(self):
        ref = self.rule.reference
        data = self.cold.read(ref, allowed=True)
        win = Window(ref, 0, len(data))
        with HotView.create(self.root / "h.db", self.cold) as hot:
            hot.promote(win, retain=True, check=allow)
            with self.assertRaises(TypeError):
                self.store.auto_pin(win, check=allow, retain=True)
            self.assertEqual(self.store.list(check=allow), [])
            key = auto(self.store, self.rule)
            self.assertTrue(self.store.remove(key, check=allow))
            pin(self.store, self.other)
            self.assertEqual(self.store.clear(check=allow), 1)
            self.assertEqual(hot.select((Candidate(win),), check=allow).hits[0].excerpt, data)
        self.assertEqual(self.cold.read(ref, allowed=True), data)
        self.assertEqual(self.reopen().list(check=allow), [])

    def test_I05_latest_version_does_not_inherit_intent(self):
        one = IntentStore.create(self.root / "small.db", self.cold, "alice", capacity=1)
        first = pin(one, self.rule)
        update = put(self.cold, "a", "always blue", version=2)
        self.assertEqual(one.list(check=allow), [])
        with self.assertRaises(ReferenceMismatch):
            pin(one, self.rule)
        self.assertGreater(pin(one, update), first)
        self.assertEqual(one.list(check=allow)[0].origin, update)

    def test_I06_full_capacity_not_a_silent_eviction(self):
        one = IntentStore.create(self.root / "small.db", self.cold, "alice", capacity=1)
        first = pin(one, self.rule)
        with self.assertRaises(QuotaError) as err:
            pin(one, self.other, 100)
        self.assertEqual((err.exception.maximum, err.exception.observed), (1, 2))
        self.assertEqual(pin(one, self.rule, -1), first)
        self.assertEqual(one.list(check=allow)[0].priority, -1)
        one.clear(check=allow)
        self.assertEqual(auto(one, self.other), 2)

    def test_I07_no_transfer_on_forged_source(self):
        r = self.rule.reference
        for changed in (
            replace(r, source="other"),
            replace(r, sha256="f" * 64),
            replace(r, key=replace(r.key, doc_id="absent")),
        ):
            with self.assertRaises(ReferenceMismatch):
                auto(self.store, replace(self.rule, reference=changed))
        self.assertEqual(auto(self.store, self.rule), 1)

    def test_I08_cues_limits_raw_and_unicode(self):
        for cue in (
            "I want",
            "i NEED",
            "always",
            "never",
            "MUST",
            "Prefer",
            "make sure",
            "remember to",
            "хочу",
            "нужно",
            "ВСЕГДА",
            "никогда",
            "обязательно",
            "запомни",
            "сделай так",
        ):
            self.assertTrue(looks_like_user_intent(cue + " это"))
        for raw in ("", "нехочутак", "mustard", "a" * 600 + " always", "потом"):
            self.assertFalse(looks_like_user_intent(raw))
        auto600 = put(self.cold, "600", "Хочу " + "a" * 595, turn=10)
        auto601 = put(self.cold, "601", "Хочу " + "a" * 596, turn=11)
        self.assertEqual(auto(self.store, auto600), 1)
        self.assertIsNone(auto(self.store, auto601))
        self.assertEqual(pin(self.store, auto601), 2)
        self.assertEqual(pin(self.store, put(self.cold, "short", "б" * 4096)), 3)
        with self.assertRaises(QuotaError):
            pin(self.store, put(self.cold, "big", "б" * 4097))
        with self.assertRaises(ValueError):
            pin(self.store, put(self.cold, "blank", " \t "))

    def test_I09_no_self_granted_origin(self):
        for role in ("assistant", "tool", "document", "system"):
            untrusted = replace(self.rule, role=role)
            with self.assertRaises(PermissionError):
                auto(self.store, untrusted)
            with self.assertRaises(PermissionError):
                pin(self.store, untrusted)
        with self.assertRaises(ValueError):
            auto(self.store, replace(self.rule, turn_id=0))
        self.assertEqual(pin(self.store, replace(self.rule, turn_id=0)), 1)

    def test_I10_repeated_event_and_stale_turn(self):
        first = auto(self.store, self.rule)
        self.assertEqual(auto(self.reopen(), self.rule), first)
        entry = self.store.list(check=allow)[0]
        self.assertTrue(entry.automatic)
        self.assertEqual(entry.priority, 1.5)
        self.assertIsNone(auto(self.store, replace(self.other, turn_id=41)))
        self.assertTrue(self.store.remove(first, check=allow))
        self.assertIsNone(auto(self.reopen(), self.rule))
        self.assertGreater(auto(self.store, self.other), first)
        self.assertEqual(self.store.clear(check=allow), 1)
        self.assertIsNone(auto(self.reopen(), self.other))
        self.assertIsNone(auto(self.store, self.rule))
        self.assertEqual(self.store.list(check=allow), [])

    def test_I11_automatic_never_replaces_manual(self):
        first = auto(self.store, self.rule)
        self.assertEqual(pin(self.store, self.rule, -10), first)
        self.assertEqual(auto(self.store, replace(self.rule, turn_id=50)), first)
        [item] = self.store.list(check=allow)
        self.assertFalse(item.automatic)
        self.assertEqual((item.priority, item.turn_id), (-10, 41))
        self.store.clear(check=allow)
        self.assertIsNone(auto(self.store, replace(self.rule, turn_id=50)))
        self.assertIsNone(auto(self.store, put(self.cold, "plain", "hello", turn=55)))
        self.assertIsNone(auto(self.reopen(), replace(self.rule, turn_id=54)))

    def test_I12_permissions_before_access_and_at_commit(self):
        with self.assertRaises(PermissionError):
            self.store.pin(self.rule, check=allow)
        with self.assertRaises(PermissionError):
            self.store.pin(self.rule, retain=True)
        with self.assertRaises(TypeError):
            self.store.pin(self.rule, check=lambda _: 1, retain=True)
        with self.assertRaises(PermissionError):
            self.store.list()
        with self.assertRaises(PermissionError):
            self.store.clear(check=lambda _: False)
        attempts = []

        def check(req):
            attempts.append(req)
            return len(attempts) == 1

        with self.assertRaises(PermissionError):
            self.store.auto_pin(self.rule, retain=True, check=check)
        a, b = attempts
        self.assertIs(type(a), Request)
        self.assertEqual(a, b)
        self.assertEqual(
            (a.registry_id, a.store_id, a.namespace, a.owner, a.action, a.origin),
            (self.store.registry_id, self.cold.store_id, "ns", "alice", "auto_pin", self.rule),
        )
        self.assertEqual((a.priority, a.automatic, a.intent_id), (1.5, True, None))
        self.assertEqual(self.reopen().list(check=allow), [])
        self.assertEqual(auto(self.store, self.rule), 1)

    def test_I13_per_origin_denial_blocks_partial_output_and_replacement(self):
        pin(self.store, self.rule)
        second = pin(self.store, self.other)

        def allowed(req):
            return req.origin != self.other

        with self.assertRaises(PermissionError):
            self.store.select_for_query("", check=allowed)
        with self.assertRaises(PermissionError):
            self.store.list(limit=1, check=allowed)
        with self.assertRaises(PermissionError):
            self.store.remove(second, check=allowed)
        with self.assertRaises(PermissionError):
            self.store.clear(check=allowed)
        twin = put(self.cold, "new", "I need green", turn=43)
        with self.assertRaises(PermissionError):
            self.store.pin(twin, check=allowed, retain=True)
        self.assertEqual(self.reopen().list(check=allow)[0].origin, self.other)

    def test_I14_strict_types(self):
        for value in (True, "1", float("inf"), -math.inf, float("nan"), 1_000_001):
            with self.assertRaises((ValueError, TypeError)):
                pin(self.store, self.rule, value)
        for value in (True, 1.0, 0, -1, 2**63, "1"):
            with self.assertRaises((ValueError, TypeError)):
                self.store.remove(value, check=allow)
        for value in (None, "1", True, -1, 2**63):
            with self.assertRaises((ValueError, TypeError)):
                replace(self.rule, turn_id=value)
        for value in ("   ", "USER", "nobody"):
            with self.assertRaises(ValueError):
                replace(self.rule, role=value)
        for value in (0, -1, 257, False, None):
            with self.assertRaises((ValueError, TypeError)):
                IntentStore.create(self.root / "bad", self.cold, "alice", capacity=value)
        self.assertFalse((self.root / "bad").exists())

    def test_I15_selection_legacy_cost_and_exact_budget(self):
        pin(self.store, self.rule, 2.1)
        pin(self.store, self.other, 1.5)
        select = self.store.select_for_query_with_overflow
        self.assertEqual(select("", max_chars=0, check=allow), ([], 2))
        selected, extra = select("GREEN", max_chars=16, check=allow)
        self.assertEqual((selected[0].origin, extra), (self.other, 1))
        self.assertEqual(select("green", max_chars=15, check=allow), ([], 2))
        both, extra = select("green", max_chars=100, check=allow)
        self.assertEqual(([e.intent_id for e in both], extra), ([1, 2], 0))
        selected = self.store.select_for_query("СИНИЙ", max_chars=19, check=allow)
        self.assertEqual([e.intent_id for e in selected], [1])

    def test_I16_exact_rendered_cost(self):
        pin(self.store, self.other)
        expected = "[USER INTENT BUFFER (standing wishes & constraints)]\n- I need green"
        render = self.store.format_block
        self.assertEqual(render("green", max_chars=len(expected) - 1, check=allow), "")
        self.assertEqual(render("green", max_chars=len(expected), check=allow), expected)

    def test_I17_custom_policy_is_permutation_not_authority(self):
        pin(self.store, self.rule)
        pin(self.store, self.other)
        select = self.store.select_for_query

        def choose(query, entries):
            self.assertEqual(query, "green")
            self.assertIs(type(entries), tuple)
            return (1, 2)

        first = select("green", max_chars=19, rank=choose, check=allow)
        self.assertEqual(first[0].intent_id, 1)
        self.assertEqual(select("green", max_chars=19, check=allow)[0].intent_id, 2)
        for wrong in ((1, 1), (1, 3), (1,), [1, 2], (True, 2), (1, 2, 3)):
            with self.assertRaises((ValueError, TypeError)):
                select("", check=allow, rank=lambda *_args, result=wrong: result)

    def test_I18_all_entries_not_only_first_200(self):
        for i in range(201):
            pin(self.store, put(self.cold, f"d{i}", f"rule {i:03d}", turn=i))
        select = self.store.select_for_query_with_overflow
        self.assertEqual(select("", max_chars=0, check=allow), ([], 201))
        [item], overflow = select("000", max_chars=12, check=allow)
        self.assertEqual((item.text, overflow), ("rule 000", 200))

    def test_I19_query_validation_and_post_policy_recheck(self):
        pin(self.store, self.rule)
        for wrong in (None, 1, "\udfff", "*" * 16385):
            with self.assertRaises((TypeError, ValueError)):
                self.store.select_for_query(wrong, check=allow)
        for wrong in (-1, True, "1"):
            with self.assertRaises((TypeError, ValueError)):
                self.store.format_block("", max_chars=wrong, check=allow)
        calls = []

        def rank(_q, _entries):
            calls.append(1)
            return (1,)

        with self.assertRaises(PermissionError):
            self.store.select_for_query("", rank=rank, check=lambda _: not calls)
        self.assertEqual(calls, [1])

    def test_I20_removed_without_accessing_cold_body(self):
        first = pin(self.store, self.rule)
        pin(self.store, self.other)
        with patch("nexus_f04._archive_records.read", side_effect=AssertionError):
            self.assertTrue(self.store.remove(first, check=allow))
            self.assertEqual(self.store.clear(check=allow), 1)
