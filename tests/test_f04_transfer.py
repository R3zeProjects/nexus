"""Pure F04 transfer: exact source, omissions, complete reply sets and sealed replay."""

import hashlib
import json
import random
import unittest
from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

from nexus_f04.batch import MappingError
from nexus_f04.bounds import QuotaError
from nexus_f04.documents import Key, Material, VersionConflict
from nexus_f04.transfer import Omission, Outcome, Scope, TransferPlan, restore_transfer

S = Scope("ns", "owner", "group-1", "policy-sensitive")
A = Material(Key("ns", "owner", "A", 1), "first", "🟢 Aster cyan! Aster amber?")
B = Material(Key("ns", "owner", "B", 1), "second", A.text)
Z = Material(Key("ns", "owner", "Z", 2), "empty", "  \r\n")
T = Material(Key("ns", "owner", "T", 2), "last", "green")


def build(*items, **kw):
    return TransferPlan(S, "op", tuple(items), **kw)


def outcomes(plan):
    return tuple(
        Outcome(t.link, t.payload, "written" if n % 2 == 0 else "reject", f"receipt-{n}")
        for n, t in enumerate(plan.tasks)
    )


def replay(plan, items):
    return restore_transfer(items, plan.manifest, expected_digest=plan.digest)


class TransferChecks(unittest.TestCase):
    def test_P01_immutable_position_identity(self):
        plan = build(A, B, A, Z, T)
        self.assertEqual(plan.snapshot.positions, (0, 1, 0, 2, 3))
        self.assertEqual(plan.snapshot.body_count, 3)
        self.assertEqual(plan.ranges, ((0, 1), (1, 2), (2, 3), (3, 3), (3, 4)))
        self.assertEqual(plan.slots, (0, 1, 2, 3))
        self.assertEqual([x.position for x in plan.tasks], [0, 1, 2, 3])
        self.assertEqual([p.input_index for p in plan.parts], [0, 1, 2, 4])
        self.assertEqual(len({p.key for p in plan.parts}), 4)
        self.assertEqual(plan.parts[0].reference, plan.parts[2].reference)
        self.assertNotEqual(plan.parts[0].reference, plan.parts[1].reference)
        self.assertNotIn(A.text, repr(plan))
        self.assertNotIn(A.text, repr(plan.tasks))
        with self.assertRaises(FrozenInstanceError):
            plan.digest = "f" * 64

    def test_P02_projection_with_holes_and_empty_inputs(self):
        plan = build(A, A, Z, T)
        reduced = plan.omit((Omission(plan.parts[1].key, "seen-1"),))
        self.assertEqual(plan.slots, (0, 1, 2))
        self.assertEqual(reduced.slots, (0, None, 1))
        self.assertEqual([t.position for t in reduced.tasks], [0, 2])
        result = reduced.project(outcomes(reduced)[::-1])
        self.assertEqual(result.public(), ["written", "dedup_skipped", "reject"])
        self.assertEqual(
            [result.by_input(i) for i in range(4)], [("written",), ("dedup_skipped",), (), ("reject",)]
        )
        self.assertNotEqual(plan.tasks[0].link, reduced.tasks[0].link)
        self.assertEqual(reduced.snapshot.seal, plan.snapshot.seal)

    def test_P03_all_skipped_no_artificial_task(self):
        source = build(A, B)
        skip = tuple(Omission(p.key, f"proof-{i}") for i, p in enumerate(source.parts))
        final = source.omit(skip[::-1])
        self.assertEqual(final.manifest, source.omit(skip).manifest)
        self.assertEqual(final.tasks, ())
        self.assertEqual(final.slots, (None, None))
        self.assertEqual(final.project(()).public(), ["dedup_skipped", "dedup_skipped"])
        self.assertEqual(replay(final, (A, B)).digest, final.digest)
        self.assertNotEqual(
            source.omit((Omission(source.parts[0].key, "alternate"), skip[1])).digest, final.digest
        )

    def test_P04_omission_is_not_a_second_cut(self):
        initial = build(A, B)
        with patch("nexus_f04._batch_source.split_source", side_effect=AssertionError):
            reduced = initial.omit((Omission(initial.parts[0].key, "proved"),))
        self.assertEqual(reduced.tasks[0].payload, A.text)
        self.assertIs(reduced.snapshot, initial.snapshot)

    def test_P05_skip_receipt_and_source_tampering(self):
        initial = build(A, B)
        first = Omission(initial.parts[0].key, "one")
        second = Omission(initial.parts[1].key, "two")
        foreign = build(B, A)
        for invalid in (
            (first, first),
            (first, replace(second, proof_id="one")),
            (Omission(foreign.parts[0].key, "x"),),
            (Omission(initial.tasks[0].link, "x"),),
        ):
            with self.assertRaises(MappingError):
                initial.omit(invalid)
        with self.assertRaises(MappingError):
            initial.omit((first,)).omit((second,))
        with self.assertRaises(TypeError):
            initial.omit([first])

    def test_P06_outcomes_complete_exact_or_none(self):
        plan = build(A, A, B)
        a, b, c = outcomes(plan)
        alien = outcomes(build(B, A, B))[0]
        for wrong in (
            (a, b),
            (a, a, c),
            (a, b, c, c),
            (alien, b, c),
            (a, b, replace(c, receipt_id=a.receipt_id)),
            (a, replace(b, payload=b.payload + " "), c),
        ):
            with self.assertRaises(MappingError):
                plan.project(wrong)
        with self.assertRaises(TypeError):
            plan.project([a, b, c])
        with self.assertRaises(TypeError):
            plan.project((a, b, object()))
        self.assertEqual(plan.project((c, b, a)).statuses, ("written", "reject", "written"))

    def test_P07_unknown_and_retired_are_not_publishable(self):
        plan = build(A)
        result = outcomes(plan)[0]
        for status in ("retired", "dedup_skipped", "pending", "ok", ""):
            with self.assertRaises(ValueError):
                plan.project((replace(result, status=status),))
        for status in ("written", "proposal", "reject", "conflict", "read", "miss", "ambiguous"):
            self.assertEqual(plan.project((replace(result, status=status),)).by_input(0), (status,))

    def test_P08_empty_shapes(self):
        self.assertEqual(build().project(()).public(), [])
        self.assertEqual(build(Z, form="one").project(()).public(), "empty")
        self.assertEqual(
            build(Z, form="document").project(()).public(), {"doc_id": "Z", "chunks": 0, "statuses": 0}
        )
        single = build(A, form="one")
        self.assertEqual(single.project(outcomes(single)).public(), "written")
        multiple = build(A, form="one", max_chars=8, overlap=2)
        result = multiple.project(outcomes(multiple))
        self.assertEqual(result.public(), f"chunked:{len(multiple.parts)}:{result.statuses[-1]}")

    def test_P09_tagged_location_and_repeat(self):
        sample = replace(A, key=replace(A.key, doc_id="D"))
        plan = build(sample, form="document")
        [task] = plan.tasks
        self.assertEqual(task.payload, "[D#1] " + A.text)
        self.assertEqual(task.payload.rindex("Aster"), 20)
        quote = plan.locate(task.link, task.payload, 20, 25)
        self.assertEqual((quote.start, quote.end, quote.text, quote.input_index), (14, 19, "Aster", 0))
        self.assertEqual(len(A.text[: quote.start].encode()), 17)
        self.assertEqual(quote.reference, plan.snapshot.references[0])
        self.assertEqual(plan.project(outcomes(plan)).public(), {"doc_id": "D", "chunks": 1, "statuses": 1})

    def test_P10_never_quote_tag_or_transformed_payload(self):
        plan = build(A, form="document")
        [task] = plan.tasks
        for start, end in ((0, 6), (5, 7), (4, 5), (9, 9), (-1, 4), (12, 11), (6, len(task.payload) + 1)):
            with self.assertRaises(MappingError):
                plan.locate(task.link, task.payload, start, end)
        with self.assertRaises(TypeError):
            plan.locate(task.link, task.payload, True, 9)
        with self.assertRaises(MappingError):
            plan.locate(build(B).tasks[0].link, task.payload, 8, 11)
        changed = task.payload.replace("amber", "azure")
        with self.assertRaises(MappingError):
            plan.locate(task.link, changed, 8, 11)

    def test_P11_overlap_and_no_normalization(self):
        text = "  a\x00b\r\nЖ🌌 e\u0301.  \n\t末  "
        plan = build(replace(A, text=text), form="document", max_chars=6, overlap=2)
        rebuilt = ""
        for step, task in enumerate(plan.tasks):
            p = plan.parts[task.position]
            self.assertEqual(p.ordinal, step)
            self.assertEqual(p.overlap, 2 if step else 0)
            quote = plan.locate(task.link, task.payload, p.prefix, len(task.payload))
            self.assertEqual(quote.text, text[p.start : p.end])
            rebuilt += quote.text[p.overlap :]
            self.assertEqual(task.payload[f"{task.payload}".index("] ") + 2 :], quote.text)
        self.assertEqual(rebuilt, text)
        self.assertEqual(plan.snapshot.read(plan.parts[0].reference), text)

    def test_P12_random_reconstruction(self):
        rnd = random.Random(9604)
        for n in range(64):
            text = "X" + "".join(rnd.choices("AB🌎Пр\n\r e\u0301.\0", k=n + 10))
            width = rnd.randint(2, 15)
            plan = build(replace(A, text=text), max_chars=width, overlap=rnd.randrange(width))
            self.assertEqual(
                "".join(t.payload[p.overlap :] for p, t in zip(plan.parts, plan.tasks, strict=True)), text
            )
            reports = list(outcomes(plan))
            rnd.shuffle(reports)
            self.assertEqual(plan.project(tuple(reports)), plan.project(outcomes(plan)))

    def test_P13_scope_and_metadata_bind_links(self):
        base = build(A)
        variants = (
            build(B),
            build(replace(A, source="other")),
            build(replace(A, key=replace(A.key, version=2))),
            TransferPlan(replace(S, policy="new"), "op", (A,)),
            TransferPlan(replace(S, generation="new"), "op", (A,)),
            TransferPlan(S, "another", (A,)),
            build(A, form="one"),
            build(A, max_chars=599),
        )
        for other in variants:
            self.assertNotEqual(base.digest, other.digest)
            self.assertNotEqual(base.tasks[0].link, other.tasks[0].link)
            with self.assertRaises(MappingError):
                other.project(outcomes(base))

    def test_P14_conflicting_material_and_wrong_scope(self):
        with self.assertRaises(VersionConflict):
            build(A, replace(A, text="changed"))
        for key in (replace(A.key, owner="new"), replace(A.key, namespace="new")):
            with self.assertRaises(ValueError):
                build(replace(A, key=key))
        for name in ("bad[", "bad#4", "bad] label"):
            with self.assertRaises(ValueError):
                build(replace(A, key=replace(A.key, doc_id=name)), form="document")
        for form in ("one", "document", "unknown"):
            with self.assertRaises(ValueError):
                build(A, B, form=form)

    def test_P15_exact_manifest_no_bodies(self):
        base = build(A, B, Z, T)
        plan = base.omit((Omission(base.parts[1].key, "verified"),))
        self.assertEqual(hashlib.sha256(plan.manifest).hexdigest(), plan.digest)
        self.assertNotIn(A.text.encode(), plan.manifest)
        self.assertNotIn(b"green", plan.manifest)
        other = replay(plan, (A, B, Z, T))
        self.assertEqual(other.manifest, plan.manifest)
        self.assertEqual(other.project(outcomes(plan)), plan.project(outcomes(plan)))
        for items in ((A, B, T), (A, B, T, Z), (A, A, Z, T), (replace(A, source="new"), B, Z, T)):
            with self.assertRaises(MappingError):
                replay(plan, items)

    def test_P16_malformed_and_noncanonical(self):
        plan = build(A)
        for encoded in (
            b"",
            b"{}",
            b"[1,2]",
            b"not-json",
            b"\xff",
            plan.manifest + b"\n",
            json.dumps(json.loads(plan.manifest), indent=1).encode(),
        ):
            with self.assertRaises(MappingError):
                restore_transfer((A,), encoded, expected_digest=hashlib.sha256(encoded).hexdigest())
        with self.assertRaises(MappingError):
            restore_transfer((A,), plan.manifest, expected_digest="f" * 64)
        with self.assertRaises(TypeError):
            restore_transfer((A,), bytearray(plan.manifest), expected_digest=plan.digest)

    def test_P17_limits_include_labels(self):
        for v in (0, -1, None, "3", True):
            with self.assertRaises((TypeError, ValueError)):
                build(A, max_chars=v)
        with self.assertRaises(TypeError):
            TransferPlan(S, "op", [A])
        with self.assertRaises(ValueError):
            Scope("ns", "owner", "🌍" * 33, "policy")
        with self.assertRaises(ValueError):
            TransferPlan(S, "o" * 129, (A,))
        with self.assertRaises(QuotaError):
            build(*((A,) * 4097))
        large = replace(A, key=replace(A.key, doc_id="D" * 1024), text="x" * 32768)
        with self.assertRaises(QuotaError) as err:
            build(large, form="document", max_chars=1, overlap=0)
        self.assertEqual(err.exception.maximum, 32 * 1024**2)
