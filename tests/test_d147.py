"""D147 failed to parse in the lab (PyMuPDF: pixmap must be grayscale or rgb). Regression tests for the fix."""
import os
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestQuestionOverlap(unittest.TestCase):
    def test_overlap_matches_hits_relevant(self):
        from rag import Element, Modality
        from rag.elements import Hit
        from rag.guardrails import hits_relevant, question_overlap
        el = Element("D1", 1, Modality.TEXT, "Customers must submit proof of address within three months.")
        hits = [Hit(element=el, score=1.0, rank=1)]
        self.assertGreater(question_overlap("proof of address within three months", hits), 0.6)
        self.assertEqual(question_overlap("recipe for biryani", hits), 0.0)
        self.assertEqual(question_overlap("anything", []), 0.0)
        self.assertTrue(hits_relevant("proof of address", hits))
        self.assertFalse(hits_relevant("recipe for biryani", hits))


class TestPngPixmap(unittest.TestCase):
    def test_every_colorspace_becomes_writable(self):
        try:
            import fitz
        except ImportError:
            self.skipTest("PyMuPDF not installed")
        from rag.parsers import _png_pixmap
        rect = fitz.IRect(0, 0, 40, 40)
        for cs in (fitz.csGRAY, fitz.csRGB, fitz.csCMYK):
            pix = _png_pixmap(fitz, fitz.Pixmap(cs, rect, False))
            self.assertIn(pix.colorspace.name, ("DeviceGray", "DeviceRGB"))
            self.assertTrue(pix.tobytes("png").startswith(b"\x89PNG"))


class TestD147(unittest.TestCase):
    def test_d147_parses_and_keeps_its_text_tables_and_images(self):
        path = ROOT / "data" / "raw" / "D147.pdf"
        if not path.exists():
            self.skipTest("data/raw/D147.pdf not present")
        try:
            import fitz  # noqa: F401
        except ImportError:
            self.skipTest("PyMuPDF not installed")
        from rag.parsers import parse_pdf
        with tempfile.TemporaryDirectory() as d:
            els = parse_pdf(str(path), "D147", os.path.join(d, "img"))
        kinds = {e.modality.name for e in els}
        self.assertEqual(kinds, {"TEXT", "TABLE", "IMAGE"})
        self.assertGreater(len(els), 100)


if __name__ == "__main__":
    unittest.main()
