"""Direct frequency updates remain typed, trusted, and isolated by fact key."""

from __future__ import annotations

import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from nexus_simple import SVYAZ, NexusMemory
from nexus_simple.memory_core.patterns import controlled_pattern

PRIOR = "Sensor Zorb transmits at 73 MHz."
BARE = "Sensor Zorb was retuned to 91 MHz."
NUMBERED = "Sensor Zorb was retuned to 91 MHz on the second run."
QUESTION = "At what frequency does Sensor Zorb transmit?"
OTHER = "Sensor Mira transmits at 67 MHz."
OTHER_QUESTION = "At what frequency does Sensor Mira transmit?"
INDEPENDENT = {
    "primary frequency": "The primary frequency of Sensor Zorb is 77 MHz.",
    "backup frequency": "The backup frequency of Sensor Zorb is 55 MHz.",
    "sample rate": "Sensor Zorb samples at 400 kHz.",
}
ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")


@contextmanager
def local_memory():
    with (
        TemporaryDirectory() as folder,
        NexusMemory(
            save_dir=folder, namespace="retune_qa", embed_provider="hash_offline", use_bpcn=False
        ) as memory,
    ):
        yield memory


def direct(memory, question=QUESTION):
    return memory.ask_context_dynamic(question)["context"]


def verified(memory):
    return {(r["entity"], r["relation"]): (r["value"], r["revision"]) for r in memory.list_facts()}


class FrequencyRetuneTests(unittest.TestCase):
    def test_qualified_retune_updates_the_direct_value_and_revision(self):
        with local_memory() as memory:
            self.assertEqual(memory.ingest_many([PRIOR]), ["written"])
            prior = direct(memory)
            self.assertEqual(prior.retrieved_value, "73 MHz")
            self.assertEqual(memory.ingest_many([NUMBERED]), ["written"])
            current = direct(memory)
            self.assertEqual(current.retrieved_value, "91 MHz")
            self.assertGreater(current.revision, prior.revision)
            self.assertIn("91 MHz", current.prompt_context)
            self.assertEqual(verified(memory), {("Sensor Zorb", "frequency"): ("91 MHz", current.revision)})

    def test_bare_retune_and_bounded_word_ordinals(self):
        with local_memory() as memory:
            self.assertEqual(memory.ingest_many([PRIOR, BARE]), ["written", "written"])
            self.assertEqual(direct(memory).retrieved_value, "91 MHz")
        for ordinal in ORDINALS:
            with self.subTest(ordinal=ordinal):
                update = controlled_pattern(f"Sensor Zorb was retuned to 91.5 MHz on the {ordinal} run.")
                self.assertIsNotNone(update)
                self.assertEqual(
                    (update.entity, update.relation, update.value), ("Sensor Zorb", "frequency", "91.5 MHz")
                )

    def test_other_relations_and_other_entity_are_not_superseded(self):
        with local_memory() as memory:
            self.assertEqual(memory.ingest_many([PRIOR, *INDEPENDENT.values(), OTHER]), ["written"] * 5)
            before = verified(memory)
            self.assertEqual(memory.ingest(NUMBERED), "written")
            after = verified(memory)
            self.assertEqual(after.keys(), before.keys())
            key = ("Sensor Zorb", "frequency")
            for independent_key in before.keys() - {key}:
                self.assertEqual(after[independent_key], before[independent_key])
            self.assertEqual(direct(memory).retrieved_value, "91 MHz")
            self.assertEqual(
                direct(memory, "What is the primary frequency of Sensor Zorb?").retrieved_value, "77 MHz"
            )
            self.assertEqual(
                direct(memory, "What is the backup frequency of Sensor Zorb?").retrieved_value, "55 MHz"
            )
            self.assertEqual(
                direct(memory, "What is the sample rate of Sensor Zorb?").retrieved_value, "400 kHz"
            )
            self.assertEqual(direct(memory, OTHER_QUESTION).retrieved_value, "67 MHz")

    def test_untrusted_input_is_only_a_proposal(self):
        with local_memory() as memory:
            self.assertEqual(memory.ingest(PRIOR), "written")
            previous = verified(memory)
            self.assertEqual(memory.ingest_many([NUMBERED], trusted=False), ["proposal"])
            self.assertEqual(verified(memory), previous)
            self.assertEqual(direct(memory).retrieved_value, "73 MHz")

    def test_trusted_but_disallowed_update_keeps_the_old_fact(self):
        with SVYAZ(router=False) as service:
            accepted = service.process(PRIOR, mode="controlled", trusted=True, allow_update=False)
            self.assertEqual(accepted.status, "written")
            denied = service.process(NUMBERED, mode="controlled", trusted=True, allow_update=False)
            self.assertEqual(denied.status, "conflict")
            readback = service.ask(QUESTION).fact
            self.assertEqual(
                (readback.value, readback.revision), (accepted.fact.value, accepted.fact.revision)
            )

    def test_wrong_temporal_direction_and_extra_clauses_do_not_write(self):
        unsupported = (
            "Sensor Zorb was retuned to 191 MHz before the second run.",
            "Sensor Zorb was retuned to 191 MHz after the second run.",
            "Sensor Zorb was retuned to 191 MHz in an old report.",
            "Sensor Zorb was retuned to 191 MHz on the eleventh run.",
            "Sensor Zorb was retuned to 191 MHz on the 2nd run.",
            "Sensor Zorb was retuned to 191 MHz on the second run if testing resumes.",
            "Sensor Zorb was not retuned to 191 MHz on the second run.",
            "Sensor Zorb was retuned to 191 MHz on the second run, or 193 MHz.",
            "Sensor Zorb broadcasts at 191 MHz on the second run.",
            "Sensor Zorb was retuned to 191 MHz on the second run " + " again" * 25 + ".",
        )
        with local_memory() as memory:
            self.assertEqual(memory.ingest(PRIOR), "written")
            previous = verified(memory)
            for sentence in unsupported:
                with self.subTest(sentence=sentence):
                    self.assertEqual(memory.ingest(sentence), "reject")
                    self.assertEqual(verified(memory), previous)
                    self.assertEqual(direct(memory).retrieved_value, "73 MHz")

    def test_ordinal_is_syntax_not_an_event_clock(self):
        with local_memory() as memory:
            self.assertEqual(memory.ingest("Sensor Zorb was retuned to 89 MHz on the tenth run."), "written")
            previous = direct(memory)
            self.assertEqual(memory.ingest(NUMBERED), "written")
            current = direct(memory)
            self.assertEqual(current.retrieved_value, "91 MHz")
            self.assertGreater(current.revision, previous.revision)

    def test_reopen_and_forget_keep_verified_update_and_unrelated_device_separate(self):
        with TemporaryDirectory() as folder:
            args = {
                "save_dir": Path(folder),
                "namespace": "reopen",
                "embed_provider": "hash_offline",
                "use_bpcn": False,
            }
            with NexusMemory(**args) as memory:
                self.assertEqual(memory.ingest_many([PRIOR, NUMBERED, OTHER]), ["written"] * 3)
                current_rev = direct(memory).revision
            with NexusMemory(**args) as reopened:
                current = direct(reopened)
                self.assertEqual((current.retrieved_value, current.revision), ("91 MHz", current_rev))
                self.assertEqual(reopened.forget_entity("Sensor Zorb"), 1)
                reopened.compact()
            with NexusMemory(**args) as reopened:
                removed = direct(reopened)
                self.assertIsNone(removed.retrieved_value)
                self.assertNotIn("Sensor Zorb", removed.prompt_context)
                self.assertEqual(direct(reopened, OTHER_QUESTION).retrieved_value, "67 MHz")
