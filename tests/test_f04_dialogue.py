"""Public F04 S07: explicit provenance for dialogue, topic and presentation."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from nexus_f04.archive import ArchiveMismatch, ColdArchive
from nexus_f04.bounds import QuotaError
from nexus_f04.dialogue import (
    DialogueStore,
    DialogueTurn,
    Request,
    SequenceConflict,
    extract_entities,
    needs_context_expansion,
)
from nexus_f04.documents import Key, Material, ReferenceMismatch, Snapshot
from nexus_f04.intents import IntentStore, Origin


def grant(_):
    return True


class DialogueChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="S07 # ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "поток ? %.sqlite"
        self.cold = ColdArchive.create(self.root / "c.db", "demo")
        self.store = DialogueStore.create(self.path, self.cold, "a", max_turns=2)
        self.a = self.origin("a", "  Inspect Sensor Zorb.  ", turn=41)
        self.b = self.origin("b", "Gateway-A uses mTLS.", role="assistant", turn=41)
        self.fact = self.origin("f", "The port of Gateway-B is 8443.", role="document")

    def origin(self, doc, text, *, role="user", turn=0, owner="a", version=1):
        material = Material(Key("demo", owner, doc, version), "utterance", text)
        batch = Snapshot((material,))
        self.cold.write(f"{owner}/{doc}/{version}", batch, retain=True)
        return Origin(batch.references[0], turn, role)

    def record(self, item, sequence, **kwargs):
        return self.store.record_turn(item, sequence=sequence, check=grant, retain=True, **kwargs)

    def reopen(self):
        return DialogueStore.open(self.path, ColdArchive.open(self.root / "c.db", "demo"), "a")

    def test_D01_separate_identifiers_and_cold_origin(self):
        self.assertEqual(self.store.max_turns, 2)
        self.assertEqual(self.store.active_topic(check=grant), "")
        self.assertEqual(self.store.recent_turns(check=grant), [])
        self.assertEqual(self.record(self.a, 7), 1)
        self.assertEqual(self.record(self.b, 11), 2)
        other = self.reopen()
        self.assertEqual(other.stream_id, self.store.stream_id)
        snapshot = other.snapshot(check=grant)
        first, last = snapshot.recent_turns
        self.assertIs(type(first), DialogueTurn)
        self.assertEqual((first.row_id, first.origin, first.role, first.sequence), (1, self.a, "user", 7))
        self.assertEqual(
            (last.row_id, last.origin.turn_id, last.role, last.sequence), (2, 41, "assistant", 11)
        )
        self.assertEqual(first.text, "Inspect Sensor Zorb.")
        self.assertNotIn(first.text, repr(first))
        self.assertNotIn(first.text.encode(), self.path.read_bytes())
        self.assertEqual(snapshot.active_topic, "Sensor Zorb")
        self.assertEqual(snapshot.active_entities, ("Sensor Zorb",))
        self.assertEqual(snapshot.focus[0].origin, self.a)

    def test_D02_stripped_window_unicode_source_coordinates(self):
        text = " \u2003\n" + "Я🌌" * 600 + "\0" + " BetaX" + "  "
        ref = self.origin("long", text)
        self.record(ref, 1)
        [item] = self.reopen().recent_turns(check=grant)
        self.assertTrue(item.clipped)
        self.assertEqual((item.start, item.end, item.original_chars), (3, 1203, len(text)))
        self.assertEqual(item.text, text[3:1203])
        self.assertEqual(self.cold.read(ref.reference, allowed=True), text)
        self.assertIn("BetaX", self.store.active_entities(check=grant))

    def test_D03_history_window_and_topic_are_distinct(self):
        self.record(self.a, 1)
        for i in range(2, 9):
            self.record(self.origin(f"d{i}", f"response {i}", role="assistant"), i)
        other = self.reopen()
        self.assertEqual([x.row_id for x in other.recent_turns(check=grant)], [7, 8])
        self.assertEqual([x.row_id for x in other.recent_turns(limit=90, check=grant)], [5, 6, 7, 8])
        self.assertEqual(other.recent_turns(limit=0, check=grant), [])
        self.assertEqual(other.active_topic(check=grant), "Sensor Zorb")

    def test_D04_touch_is_not_a_turn_or_a_fact(self):
        self.record(self.a, 1)
        self.store.touch_entities(self.fact, sequence=2, check=grant, retain=True)
        self.reopen().touch_entities(self.fact, sequence=2, check=grant, retain=True)
        self.assertEqual(self.store.active_topic(check=grant), "Gateway-B")
        self.assertEqual(len(self.store.recent_turns(check=grant)), 1)
        self.assertEqual(self.record(self.b, 3), 2)
        self.assertEqual(self.store.active_entities(check=grant), ["Gateway-B", "Sensor Zorb"])

    def test_D05_assistant_backfills_but_does_not_override(self):
        self.record(self.b, 1)
        self.assertEqual(self.store.active_topic(check=grant), "Gateway-A")
        self.record(self.a, 2)
        self.record(self.b, 3)
        self.assertEqual(self.store.active_topic(check=grant), "Sensor Zorb")
        self.record(self.b, 4, extra_entities=("Service", "Custom", "custom"))
        self.assertEqual(self.store.active_entities(check=grant)[:3], ["custom", "Service", "Gateway-A"])
        self.assertTrue(self.store.snapshot(check=grant).focus[0].explicit)

    def test_D06_nonuser_messages_never_create_rules(self):
        intents = IntentStore.create(self.root / "rules.db", self.cold, "a")
        user = self.origin("blue", "always use BlueModule", turn=1)
        self.record(user, 1)
        self.assertEqual(intents.list(check=grant), [])
        key = intents.auto_pin(user, check=grant, retain=True)
        for seq, role in ((2, "system"), (3, "tool")):
            item = self.origin(role, "always use RedModule", role=role)
            self.record(item, seq)
            with self.assertRaises(PermissionError):
                self.record(item, seq + 20, extra_entities=("RedModule",))
        self.assertEqual(self.store.active_topic(check=grant), "BlueModule")
        self.store.clear(check=grant)
        self.assertEqual(self.store.active_entities(check=grant), [])
        self.assertEqual(intents.list(check=grant)[0].intent_id, key)
        self.assertEqual(self.cold.read(user.reference, allowed=True), "always use BlueModule")

    def test_D07_stale_reference_not_relabelled(self):
        self.record(self.a, 1)
        updated = self.origin("a", "Inspect Reactor Alpha.", version=2)
        self.assertEqual(self.reopen().recent_turns(check=grant), [])
        self.assertEqual(self.store.active_entities(check=grant), [])
        with self.assertRaises(ReferenceMismatch):
            self.record(self.a, 2)
        self.assertEqual(self.record(updated, 2), 2)
        self.assertEqual(self.reopen().active_topic(check=grant), "Reactor Alpha")

    def test_D08_distinct_owner_and_archive_generation(self):
        b = self.origin("a", "Inspect Sensor Zorb.", owner="b")
        with self.assertRaises(ArchiveMismatch):
            self.record(b, 1)
        with self.assertRaises(ArchiveMismatch):
            DialogueStore.open(self.path, self.cold, "b")
        with self.assertRaises(ArchiveMismatch):
            DialogueStore.open(self.path, ColdArchive.open(self.root / "c.db", "other"), "a")
        with self.assertRaises(ArchiveMismatch):
            DialogueStore.open(self.path, ColdArchive.create(self.root / "copy", "demo"), "a")
        with self.assertRaises(ReferenceMismatch):
            self.record(replace(self.a, reference=replace(self.a.reference, source="other")), 1)
        self.assertEqual(self.store.recent_turns(check=grant), [])

    def test_D09_replay_conflict_and_monotonic_rows(self):
        self.assertEqual(self.record(self.a, 12), self.record(self.a, 12))
        self.assertEqual(self.reopen().record_turn(self.a, sequence=12, retain=True, check=grant), 1)
        with self.assertRaises(SequenceConflict):
            self.record(self.b, 12)
        with self.assertRaises(SequenceConflict):
            self.record(self.a, 12, extra_entities=("Other",))
        with self.assertRaises(SequenceConflict):
            self.record(self.a, 11)
        self.assertEqual(self.record(self.a, 13), 2)
        self.store.clear(check=grant)
        self.assertIsNone(self.record(self.a, 13))
        self.assertEqual(self.reopen().recent_turns(check=grant), [])
        self.assertEqual(self.record(self.a, 14), 3)

    def test_D10_repeat_touch_after_clear_never_reactivates(self):
        self.store.touch_entities(self.fact, sequence=7, check=grant, retain=True)
        self.store.clear(check=grant)
        self.reopen().touch_entities(self.fact, sequence=7, check=grant, retain=True)
        self.assertEqual(self.store.active_entities(check=grant), [])
        with self.assertRaises(SequenceConflict):
            self.record(self.a, 7)
        self.assertEqual(self.record(self.a, 8), 1)

    def test_D11_blank_and_bounds(self):
        empty = self.origin("empty", "   \n  ")
        self.assertIsNone(self.record(empty, 1))
        self.assertEqual(self.store.recent_turns(check=grant), [])
        long = self.origin("large", "a" * 65537)
        with self.assertRaises(QuotaError):
            self.record(long, 2)
        self.assertEqual(self.record(self.origin("ok", "a" * 65536), 2), 1)
        self.assertEqual(len(self.store.recent_turns(check=grant)[0].text), 1200)
        with self.assertRaises(QuotaError):
            self.store.expand_query("q" * 16385, check=grant)

    def test_D12_event_and_role_validation(self):
        for bad in (0, -1, None, True, 1.0, 2**63, "1"):
            with self.assertRaises((ValueError, TypeError)):
                self.record(self.a, bad)
        for bad in ("user", self.a.reference, None):
            with self.assertRaises(TypeError):
                self.record(bad, 1)
        with self.assertRaises(PermissionError):
            self.record(self.fact, 1)
        with self.assertRaises(PermissionError):
            self.store.touch_entities(self.b, sequence=1, check=grant, retain=True)
        for bad in ([], ("  ",), ("x" * 257,), ("x",) * 9, (False,), ("inner\nline",)):
            with self.assertRaises((TypeError, ValueError)):
                self.record(self.a, 1, extra_entities=bad)
        self.assertEqual(self.record(self.a, 1), 1)

    def test_D13_late_permissions_and_authorized_labels(self):
        seen = []

        def changed(req):
            seen.append(req)
            return len(seen) == 1

        with self.assertRaises(PermissionError):
            self.store.record_turn(self.a, sequence=1, extra_entities=("new",), check=changed, retain=True)
        first = seen[0]
        self.assertIs(type(first), Request)
        self.assertEqual(first, seen[-1])
        self.assertEqual(
            (first.stream_id, first.store_id, first.namespace, first.owner),
            (self.store.stream_id, self.cold.store_id, "demo", "a"),
        )
        self.assertEqual(
            (first.action, first.origin, first.sequence, first.extra_entities),
            ("record_turn", self.a, 1, ("new",)),
        )
        self.assertEqual(self.record(self.b, 1), 1)
        self.assertEqual(self.reopen().active_topic(check=grant), "Gateway-A")

    def test_D14_cues_and_entities(self):
        self.assertEqual(extract_entities("The frequency of Sensor Zorb is 91 MHz."), ["Sensor Zorb"])
        self.assertEqual(
            extract_entities("Документ о станции Луна-12 и проекте Сириус.")[-2:], ["Луна-12", "Сириус"]
        )
        self.assertEqual(extract_entities("Check Gateway-A and config_file."), ["Gateway-A", "config_file"])
        self.assertEqual(extract_entities("Now switch focus to Sensor Zorb.", max_items=0), [])
        for text in ("Какой у него порт и протокол?", "How fast is it?", "А дальше?", "limit?"):
            self.assertTrue(needs_context_expansion(text))
        self.assertFalse(needs_context_expansion("  "))
        self.assertFalse(
            needs_context_expansion("please compare numeric values from several independent test cases")
        )

    def test_D15_new_subject_wins_in_both_languages(self):
        self.record(self.a, 1)
        for q in ("What is its frequency?", "Какой у него порт и протокол?", "А дальше?"):
            self.assertEqual(self.store.expand_query(q, check=grant), q + " (Sensor Zorb)")
        for q in (
            "Какая частота у Сириус?",
            "Check Gateway-A. How hot is it?",
            "Let us check Reactor Alpha. Какая у него температура охлаждения?",
            "What is the frequency of Sensor Zorb?",
            "",
        ):
            self.assertEqual(self.reopen().expand_query(q, check=grant), q)

    def test_D16_topic_survives_noise_and_eight_entity_cap(self):
        self.record(self.a, 1)
        for seq, text in enumerate(("Always keep it below 100 MHz.", "Okay, noted.", "Да, это так."), 2):
            self.record(self.origin(f"d{seq}", text), seq)
        self.assertEqual(self.store.active_topic(check=grant), "Sensor Zorb")
        self.record(self.a, 5, extra_entities=tuple(f"X{i}" for i in range(8)))
        self.assertEqual(self.store.active_entities(check=grant), [f"X{i}" for i in reversed(range(8))])

    def test_D17_remove_uses_full_original_not_window(self):
        origin = self.origin("long", "." * 1300 + " SecretBot")
        self.record(origin, 1)
        self.record(self.origin("ok", "SecretBot2 remains"), 2)
        self.assertEqual(self.store.remove_entity("secretbot", check=grant), 1)
        self.assertEqual(self.store.remove_entity("secretbot", check=grant), 0)
        self.assertEqual([t.row_id for t in self.reopen().recent_turns(check=grant)], [2])
        self.assertEqual(self.store.active_topic(check=grant), "SecretBot2")
        self.assertTrue(self.cold.read(origin.reference, allowed=True).endswith("SecretBot"))

    def test_D18_remove_literal_and_clear_touch(self):
        self.store.touch_entities(self.fact, sequence=1, check=grant, retain=True)
        self.assertEqual(self.store.remove_entity("Gateway-B", check=grant), 0)
        self.assertEqual(self.store.active_topic(check=grant), "")
        self.record(self.origin("x", "set alpha[1] here"), 2)
        self.assertEqual(self.store.remove_entity("alpha[1]", check=grant), 1)
        self.assertEqual(self.store.remove_entity("", check=grant), 0)
        self.assertEqual(self.store.recent_turns(check=grant), [])

    def test_D19_render_never_exceeds_budget(self):
        self.record(self.a, 1)
        self.record(self.origin("tail", "answer " + "a" * 400, role="assistant"), 2)
        render = self.store.format_block
        full = render(check=grant)
        self.assertIn("[ACTIVE CONVERSATION CONTEXT]", full)
        self.assertIn("Active topic/entities: Sensor Zorb", full)
        self.assertIn("- user: Inspect Sensor Zorb.", full)
        self.assertIn("...", full)
        self.assertLess(full.index("- user:"), full.index("- assistant:"))
        self.assertEqual(render(max_chars=len(full), check=grant), full)
        self.assertEqual(render(max_chars=1, check=grant), "")
        for size in (0, 10, 26, 40, 73, 123, 180, len(full) - 1):
            self.assertLessEqual(len(render(max_chars=size, check=grant)), size)

    def test_D20_invalid_parameters_do_not_create_files(self):
        bad = self.root / "invalid"
        for max_turns in (False, 0, -1, 65, None, "2", 2.0):
            with self.assertRaises((ValueError, TypeError)):
                DialogueStore.create(bad, self.cold, "a", max_turns=max_turns)
        self.assertFalse(bad.exists())
        for wrong in (True, -1, None, 1.0, "1"):
            with self.assertRaises((ValueError, TypeError)):
                self.store.format_block(max_chars=wrong, check=grant)
        for wrong in ("x", 1.0, -1, True):
            with self.assertRaises((ValueError, TypeError)):
                self.store.recent_turns(limit=wrong, check=grant)

    def test_D30_equal_text_three_distinct_messages_and_no_implicit_trust(self):
        human = self.origin("orion", "Orion", turn=13)
        assistant = self.origin("reply", "Saturn | color = cyan", role="assistant", turn=0)
        self.record(human, 7)
        self.record(assistant, 8)
        self.assertEqual(self.store.active_topic(check=grant), "Orion")
        self.record(replace(human, role="assistant", turn_id=0), 9)
        self.record(human, 10)
        rows = self.store.recent_turns(limit=4, check=grant)
        self.assertEqual([x.row_id for x in rows], [1, 2, 3, 4])
        self.assertEqual([x.role for x in rows], ["user", "assistant", "assistant", "user"])
        self.assertEqual([x.source_turn_id for x in rows], [13, None, None, 13])
        self.assertEqual([x.source for x in rows], ["utterance"] * 4)
        self.assertEqual([x.sequence for x in rows], [7, 8, 9, 10])
        self.assertEqual(self.reopen().active_topic(check=grant), "Orion")
