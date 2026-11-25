"""
Unit tests for retrieval/case_numbers.py: case numbers in a user's text and
the exact case-number index.

Run from rag_pipeline/:
    python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from retrieval.case_numbers import CaseNumberIndex, parse_case_numbers  # noqa: E402


class ParseTests(unittest.TestCase):
    def test_forms(self):
        self.assertEqual(parse_case_numbers("คำพิพากษาศาลฎีกาที่ 52/2567 มีเนื้อความว่าอย่างไรบ้าง"), ["52/2567"])
        self.assertEqual(parse_case_numbers("ฎ.1234/2560 กับ ฎีกา 382 - 383/2471"), ["1234/2560", "382-383/2471"])
        self.assertEqual(parse_case_numbers("ฎีกาที่ ๕๒/๒๕๖๗ และ 52 / 2567 อีกครั้ง"), ["52/2567"])

    def test_not_case_numbers(self):
        for text in ["มาตรา 193/30", "วันที่ 6/11/2569", "1.5/2560", "ปี 2567", "123/1999", ""]:
            self.assertEqual(parse_case_numbers(text), [], text)


META = [{"case_number": "คำพิพากษาศาลฎีกาที่ 52/2567"}, {"case_number": "คำพิพากษาศาลฎีกาที่ 382 - 383/2471"},
        {"case_number": "คำพิพากษาศาลฎีกาที่ ครพ. 1020/2567"}, {"case_number": "คำพิพากษาศาลฎีกาที่ 1586/2542"},
        {"case_number": "คำพิพากษาศาลฎีกาที่ 1586/2542"}, {"case_number": "คำพิพากษาศาลฎีกาที่ 1586/2542"}]
DOCID_TO_ROWS = {"a": [0], "b": [1], "c": [2], "d": [3, 4], "e": [5], "f": []}


class IndexTests(unittest.TestCase):
    def test_lookup(self):
        index = CaseNumberIndex(META, DOCID_TO_ROWS)
        self.assertEqual(index.docids("52/2567"), ["a"])
        self.assertEqual([index.docids(n) for n in ("382/2471", "383/2471", "382-383/2471")], [["b"]] * 3)
        self.assertEqual(index.docids("1020/2567"), ["c"])  # the prefix is optional
        self.assertEqual(index.docids("1586/2542"), ["d", "e"])  # one judgment, two headnote records
        self.assertEqual(index.docids("1/2500"), [])


class CaseNumberKeysTests(unittest.TestCase):
    def test_joined_and_prefixed_numbers_share_a_key(self):
        from retrieval.case_numbers import case_number_keys
        one = case_number_keys("คำพิพากษาศาลฎีกาที่ 1131/2533")
        self.assertTrue(one & case_number_keys("คำพิพากษาศาลฎีกาที่ 1131 - 1132/2533"))
        self.assertTrue(one & case_number_keys("คำพิพากษาศาลฎีกาที่ ADMIN 1131/2533"))
        self.assertFalse(one & case_number_keys("คำพิพากษาศาลฎีกาที่ 1131/2534"))
        self.assertEqual(case_number_keys(None), set())


if __name__ == "__main__":
    unittest.main()
