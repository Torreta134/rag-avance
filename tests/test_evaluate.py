"""python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluate as ev


class TestEvaluate(unittest.TestCase):
    def test_exact_match_y_f1(self):
        self.assertEqual(ev.exact_match("The Normans.", ["normans"]), 1.0)
        self.assertEqual(ev.token_f1("by the 5th century", ["5th century"]), 0.8)
        self.assertEqual(ev.token_f1("x", ["y"]), 0.0)

    def test_parseo(self):
        self.assertEqual(ev.parse_response("ANSWER: a\nEVIDENCE: b"), ("a", "b", False, True))
        self.assertTrue(ev.parse_response("INSUFFICIENT_EVIDENCE")[2])
        self.assertFalse(ev.parse_response("solo texto")[3])
        self.assertEqual(ev.parse_response(""), ("", "", False, False))

    def test_cita_tolera_salto_de_linea(self):
        self.assertIn(ev.normalize_for_citation("dioxide (CO2)."), ev.normalize_for_citation("carbon dioxide (CO\n2)."))

    def test_cita_literal_no_basta(self):
        self.assertFalse(ev.evidence_supports("their official rank was nebulous", ["Han Chinese"]))
        self.assertTrue(ev.evidence_supports("the Han Chinese occupying the lowest rank", ["Han Chinese"]))


if __name__ == "__main__":
    unittest.main()
