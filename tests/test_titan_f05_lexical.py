"""F05.S02 differential tests: compare lexical inputs to the installed Nexus v0.7.4 path."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from itertools import product
from pathlib import Path
import json
import random
import re
import unittest
from unittest.mock import patch

from nexus_simple.lexical_data import LEXICAL_RULES
from nexus_simple.memory_core import language as old
from nexus_simple.retrieval import evidence as previous
from nexus_f05.lexical import LexicalAnalyzer, LexicalLimit, sentence_ranges

FIX = Path(__file__).resolve().parent / "fixtures" / "titan_f05"
BACKEND = {"_FallbackStemmer":"fallback","SnowballStemmer":"snowball"}[type(old._DEFAULT_STEMMER).__name__]
RULES = LEXICAL_RULES


def read(name):
    return [json.loads(x) for x in (FIX/name).read_text(encoding="utf-8").splitlines()]


def pattern_reference(text):
    pos = 0
    pieces = []
    for m in re.finditer(r"(?<=[.!?])\s+|\n+", text):
        if text[pos:m.start()].strip():
            pieces.append((pos,m.start()))
        pos = m.end()
    if text[pos:].strip():
        pieces.append((pos,len(text)))
    return tuple(pieces)


class LexicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = LexicalAnalyzer.from_rules(RULES, backend=BACKEND)

    def test_l01_frozen(self):
        rows = read("lexical-inputs.jsonl")
        header, *expected = read("lexical-"+BACKEND+".jsonl")
        self.assertEqual(len(rows), 25)
        self.assertEqual(header["profile"], BACKEND)
        for case, ref in zip(rows,expected,strict=True):
            raw = case["text"]
            packet = self.analyzer.prepare(case["source"], raw)
            self.assertIs(packet.require(self.analyzer.profile), packet)
            self.assertEqual(packet.source, ref["source"])
            self.assertEqual(packet.input_bytes, ref["total"])
            self.assertEqual(list(self.analyzer.terms(raw)),ref["terms"])
            self.assertEqual(list(self.analyzer.tokens(raw)),ref["tokens"])
            actual = []
            for part in packet.sentences:
                self.assertEqual(raw[part.start:part.end],part.text)
                self.assertEqual(part.frequencies,tuple(Counter(previous.tokens(part.text)).items()))
                actual.append([part.start,part.end,part.text,dict(part.frequencies),part.length])
            self.assertEqual(actual,ref["spans"])
        print(json.dumps({"frozen":len(rows),"backend":BACKEND,"version":self.analyzer.profile.version}))

    def test_l02_ranges(self):
        alphabet = "A.?! \t\n\r"
        count = 0
        for n in range(6):
            for chars in product(alphabet,repeat=n):
                text = "".join(chars)
                self.assertEqual(sentence_ranges(text),pattern_reference(text))
                count += 1
        self.assertEqual(count,37449)
        extended = alphabet+"１… \u2028\u2029\u3000\x85🙋🏽Ие\u0301。\x00"
        rnd = random.Random(50502)
        for _ in range(1536):
            text = "".join(rnd.choices(extended,k=rnd.randint(0,100)))
            expected = pattern_reference(text)
            self.assertEqual(sentence_ranges(text),expected)
            if count % 16 == 0:
                old_index = previous.EvidenceIndex()
                old_index.add("x",text)
                self.assertEqual(tuple((e.start,e.end) for e in old_index.docs),expected)
            count += 1
        print(json.dumps({"short":37449,"additional":1536,"seed":50502}))

    def test_l03_words(self):
        samples = list(RULES["stop_words"])
        for suffix in RULES["stemmer"]["fallback_suffixes"]:
            samples.extend([prefix+suffix for prefix in ("", "a", "яю", "оку", "ABCD", "ДАТЧИК")])
        samples += ["1234 00 0XFF 0x80 ελληνική ПРИВЕТ", "ß ℕÆ café Cafe\u0301. a_B_то_74", "Песня_FOO42 тест",
                    "ёжик ёжик ЁЖИК ЕЖИК", "wordWordわたし𐐀𐐨", "и AND или... then ß ẞ"]
        rng = random.Random(505021)
        corpus = "½ßІ’яяёЁsАГЕНТ!-?123０９_ş\n!?\u2028🙂\u0301ЖЖёёлдtheting 𝟝㎏中午"
        samples.extend("".join(rng.choices(corpus,k=rng.randint(0,67))) for _ in range(1200))
        for text in samples:
            self.assertEqual(list(self.analyzer.terms(text)),old.terms(text))
            self.assertEqual(list(self.analyzer.tokens(text)),previous.tokens(text))
            p = self.analyzer.prepare("source", text)
            for part in p.sentences:
                self.assertEqual(dict(part.frequencies),Counter(previous.tokens(part.text)))
        print(json.dumps({"word_cases":len(samples),"suffixes":len(RULES["stemmer"]["fallback_suffixes"]),
                          "stop_words":len(RULES["stop_words"])}))

    def test_l04_caps(self):
        a = self.analyzer
        raw = "  ё.\n🍎"
        size = len(("🚥"+raw).encode("utf-8"))
        for cap in (size,size+1):
            p = a.prepare("🚥",raw,available_bytes=cap,available_sentences=2)
            self.assertEqual(p.input_bytes, size)
            self.assertEqual(len(p.sentences),2)
        with patch.object(LexicalAnalyzer,"tokens",side_effect=AssertionError):
            for opts in (dict(available_bytes=size-1),dict(available_sentences=1),
                         dict(available_bytes=0),dict(available_sentences=0)):
                with self.assertRaises(LexicalLimit):
                    a.prepare("🚥",raw,**opts)
        self.assertEqual(a.prepare("x"," ",available_bytes=2,available_sentences=0).sentences, ())
        with self.assertRaises(LexicalLimit):
            a.prepare("x","",available_bytes=0)
        for b in (-1,True,False,1.3,"10",None,2**63):
            with self.assertRaises((ValueError,TypeError)):
                a.prepare("x","",available_bytes=b)
            with self.assertRaises((ValueError,TypeError)):
                a.prepare("x","",available_sentences=b)
        for value in (None, 42, False, [], b"test"):
            with self.assertRaises(TypeError):
                a.prepare("x",value)
            with self.assertRaises(TypeError):
                a.tokens(value)
            with self.assertRaises(TypeError):
                sentence_ranges(value)
        with self.assertRaises(ValueError):
            a.prepare("","ok")
        with self.assertRaises(UnicodeEncodeError):
            a.prepare("bad","lone \ud800")

    def test_l05_profile(self):
        a = self.analyzer
        self.assertEqual(a.profile.backend, BACKEND)
        self.assertEqual(LexicalAnalyzer.from_rules(RULES).profile,a.profile)
        base = a.prepare("sensor", "running система Системами")
        for field in ("version","backend","unicode_version","rules_id","algorithm"):
            with self.assertRaises(ValueError):
                base.require(replace(a.profile,**{field:"not-the-same"}))
        bad = deepcopy(RULES)
        independent = LexicalAnalyzer.from_rules(bad,backend=BACKEND)
        bad["stemmer"]["fallback_suffixes"].clear()
        bad["stop_words"].append("лампа")
        self.assertEqual(independent.prepare("sensor","running система Системами"),base)
        for rules in [bad, {}, {"stemmer":"malformed"},None]:
            with self.assertRaises((ValueError,TypeError)):
                LexicalAnalyzer.from_rules(rules)
        with self.assertRaises(ValueError):
            LexicalAnalyzer.from_rules(RULES,backend="mistyped")
        with patch("nexus_f05.lexical.find_spec",return_value=None):
            self.assertEqual(LexicalAnalyzer.from_rules(RULES).profile.backend,"fallback")
            with self.assertRaises(ImportError):
                LexicalAnalyzer.from_rules(RULES, backend="snowball")
        with patch("nexus_f05.lexical.find_spec",return_value=object()), \
             patch("nexus_f05.lexical._snowball",side_effect=ImportError("broken optional provider")):
            with self.assertRaises(ImportError):
                LexicalAnalyzer.from_rules(RULES)
            self.assertEqual(LexicalAnalyzer.from_rules(RULES,backend="fallback").profile.backend,"fallback")
        if BACKEND == "snowball":
            f = LexicalAnalyzer.from_rules(RULES,backend="fallback")
            self.assertNotEqual(f.terms("running система"),a.terms("running система"))
            with self.assertRaises(ValueError):
                base.require(f.profile)

    def test_l06_reentry_and_errors(self):
        a = self.analyzer
        text = "Running systems. Another sentence. Датчик Омега."
        expected = a.prepare("x",text)
        with self.assertRaises(FrozenInstanceError):
            expected.sentences[0].length = 1
        with patch.object(LexicalAnalyzer,"tokens",side_effect=[("first",),MemoryError("failure")]):
            with self.assertRaises(MemoryError):
                a.prepare("x",text)
        with patch.object(old,"terms",side_effect=AssertionError), \
             patch.object(previous,"tokens",side_effect=AssertionError):
            self.assertEqual(a.prepare("x",text),expected)
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(list(pool.map(lambda i:a.prepare("x",text), range(48))), [expected]*48)


if __name__ == "__main__":
    unittest.main()
