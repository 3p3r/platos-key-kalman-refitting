"""Tests for the controlled field-guide grammar."""

from pathlib import Path
import unittest

from pk.chapter import parse


GUIDE = Path(__file__).resolve().parents[1] / "docs" / "field-guide.txt"
REVISION = "Revise the capital of Vorneth from Drevalis to Ulmaret."
WITHDRAWAL = "Withdraw Ostrevik as the capital of Halvune."


class ChapterTest(unittest.TestCase):
    def setUp(self):
        self.guide = GUIDE.read_text(encoding="utf-8")

    def test_guide(self):
        initial, final, ignored = parse(self.guide)
        expected = [
            ("Vorneth", "Drevalis"),
            ("Halvune", "Ostrevik"),
            ("Cindovar", "Pelmora"),
            ("Reskavel", "Mirzeth"),
            ("Mavorek", "Thespran"),
            ("Lethivar", "Norevyn"),
            ("Braskel", "Zelmari"),
            ("Kestrune", "Valdorin"),
        ]
        self.assertEqual(list(initial.items()), expected)
        self.assertEqual(list(final.items()), [("Vorneth", "Ulmaret"), *expected[2:]])
        self.assertEqual(ignored, [
            "Contour lines help readers trace changes in elevation.",
            "Coastal profiles are useful when comparing maps at different scales.",
        ])

    def test_malformed_and_conflicting_revisions(self):
        cases = [
            (REVISION, "Revise Vorneth to Ulmaret.", "invalid revision"),
            (REVISION, REVISION.removesuffix("."), "invalid revision"),
            (REVISION, REVISION.replace("Drevalis", "Pelmora"), "conflicting revision"),
            (WITHDRAWAL, "Withdraw Drevalis as the capital of Halvune.", "conflicting revision"),
            (WITHDRAWAL, REVISION, "conflicting revision"),
            (REVISION, REVISION.replace("Ulmaret", "Ostrevik"), "duplicate capital"),
            (REVISION, REVISION.replace("Vorneth", "Durmavel"), "unknown country"),
            (WITHDRAWAL, WITHDRAWAL.replace("Halvune", "Durmavel"), "unknown country"),
        ]
        for original, replacement, error in cases:
            with self.subTest(replacement=replacement):
                with self.assertRaisesRegex(ValueError, error):
                    parse(self.guide.replace(original, replacement))

    def test_duplicate_base_entries(self):
        for fact in (
            "The capital of Vorneth is Drevalis.",
            "The capital of Vorneth is Ulmaret.",
            "The capital of Durmavel is Drevalis.",
        ):
            with self.subTest(fact=fact):
                document = self.guide.replace("## Revisions", f"{fact}\n\n## Revisions")
                with self.assertRaisesRegex(ValueError, "duplicate country or capital"):
                    parse(document)

    def test_base_paraphrases_are_ignored(self):
        paraphrases = [
            "Vorneth's capital is Drevalis.",
            "Ostrevik serves as Halvune's capital.",
        ]
        insertion = "\n".join(paraphrases) + "\n\n## Revisions"
        document = self.guide.replace("## Revisions", insertion)
        initial, final, ignored = parse(document)
        original_initial, original_final, original_ignored = parse(self.guide)
        self.assertEqual(initial, original_initial)
        self.assertEqual(final, original_final)
        self.assertEqual(ignored, original_ignored + paraphrases)
