from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import generate_srt
import kokoro_dictionary as kd


SAMPLE_PAIRS = [
    ("Aster", "As-ter"),
    ("Rook", "Roo-k"),
    ("Stone Gate", "Stohn Gayt"),
]


class KokoroDictionaryTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dictionary = Path(temp.name) / "dictionary.json"
        self.dictionary.write_text(
            json.dumps({
                "version": 1,
                "entries": {
                    "Aster": "As-ter",
                    "Rook": {"phonetic": "Roo-k", "case_sensitive": True},
                    "Stone Gate": "Stohn Gayt",
                },
            }),
            encoding="utf-8",
        )

    def test_sample_terms_round_trip(self) -> None:
        for original, phonetic in SAMPLE_PAIRS:
            with self.subTest(term=original):
                converted = kd.to_phonetic(f"The story of {original} begins.", self.dictionary)
                self.assertEqual(converted, f"The story of {phonetic} begins.")
                self.assertEqual(kd.to_original(converted, self.dictionary), f"The story of {original} begins.")

    def test_case_sensitivity_preserves_unrelated_word(self) -> None:
        text = "The Rook appeared near a rook at Stone Gate."
        phonetic = kd.to_phonetic(text, self.dictionary)
        self.assertEqual(phonetic, "The Roo-k appeared near a rook at Stohn Gayt.")
        self.assertEqual(kd.to_original(phonetic, self.dictionary), text)

    def test_multiline_and_punctuation_boundaries(self) -> None:
        text = "On Stone\nGate, Aster's name echoes."
        phonetic = kd.to_phonetic(text, self.dictionary)
        self.assertEqual(phonetic, "On Stohn Gayt, As-ter's name echoes.")
        self.assertEqual(kd.to_original(phonetic, self.dictionary), "On Stone Gate, Aster's name echoes.")

    def test_idempotent_phonetic_and_original(self) -> None:
        sample = "Welcome to As-ter and Stone Gate."
        self.assertEqual(kd.to_phonetic(sample, self.dictionary), "Welcome to As-ter and Stohn Gayt.")
        self.assertEqual(kd.to_original(kd.to_phonetic(sample, self.dictionary), self.dictionary), "Welcome to Aster and Stone Gate.")

    def test_add_update_and_remove_entry(self) -> None:
        kd.add_entry("Silver Shore", "Sil-ver Shor", path=self.dictionary)
        self.assertEqual(kd.to_phonetic("Silver Shore.", self.dictionary), "Sil-ver Shor.")
        kd.add_entry("Silver Shore", "Sil-vur Shor", path=self.dictionary)
        self.assertEqual(kd.to_phonetic("Silver Shore.", self.dictionary), "Sil-vur Shor.")
        self.assertTrue(kd.remove_entry("silver shore", path=self.dictionary))
        self.assertFalse(kd.remove_entry("silver shore", path=self.dictionary))
        self.assertEqual(kd.to_phonetic("Silver Shore.", self.dictionary), "Silver Shore.")

    def test_generate_srt_restores_original_spellings(self) -> None:
        cleaned = generate_srt.clean_display_text("In As-ter -- Roo-k walked toward Stohn Gayt.", self.dictionary)
        self.assertEqual(cleaned, "In Aster \u2014 Rook walked toward Stone Gate.")
        sentences = generate_srt.split_sentences("Beware of Roo-k. Return to Stohn Gayt.", self.dictionary)
        self.assertEqual(sentences, ["Beware of Rook.", "Return to Stone Gate."])

    def test_web_ui_does_not_expose_dictionary(self) -> None:
        import web_ui

        self.assertNotIn("kokoro_dictionary", web_ui.get_config())
        paths = {route.path for route in web_ui.app.routes}
        self.assertNotIn("/api/kokoro-dictionary", paths)
        self.assertEqual(kd.to_phonetic("Aster.", self.dictionary), "As-ter.")


if __name__ == "__main__":
    unittest.main()
