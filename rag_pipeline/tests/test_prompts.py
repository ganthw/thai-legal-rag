"""
Unit tests for generation/prompts.py's context block: plain passages (the
four comparison cards) are unchanged, and a passage with its case's headnote
(the chat) is shown headnote first, then the matched chunk with the part of
the judgment it is from.

Run from rag_pipeline/:
    python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from generation.prompts import HEADNOTE_CHARS, clip, format_context_block  # noqa: E402


def passage(**kw):
    return {"case_number": "123/2560", "year": 2560, "law": "ป.พ.พ. ม. 1382", "text": "ส่วนที่ตรง", **kw}


class ContextBlockTests(unittest.TestCase):
    def test_plain_passage_is_unchanged(self):
        self.assertEqual(format_context_block([passage(section="supreme_court")]),
                         "[1] คำพิพากษาศาลฎีกาที่ 123/2560 (2560)\n"
                         "    กฎหมายที่เกี่ยวข้อง: ป.พ.พ. ม. 1382\n"
                         "    ส่วนที่ตรง")

    def test_headnote_then_labelled_match(self):
        block = format_context_block([passage(short_text="หลัก\nของคดี", section="supreme_court")])
        self.assertEqual(block.splitlines()[2:], ["    บทสรุปย่อของคดี: หลัก ของคดี",
                                                  "    ส่วนที่ค้นเจอ (คำวินิจฉัยของศาลฎีกา): ส่วนที่ตรง"])

    def test_matched_headnote_is_not_repeated(self):
        block = format_context_block([passage(short_text="หลัก", section="headnote", text="ป.พ.พ. ม. 1382 หลัก")])
        self.assertEqual(block.splitlines()[2:], ["    บทสรุปย่อของคดี: หลัก"])

    def test_headnote_part_past_the_clip_is_shown(self):
        tail = "ส่วนท้ายของบทสรุปย่อที่ยาวมาก"
        block = format_context_block([passage(short_text="คำ " * HEADNOTE_CHARS + tail,
                                              section="headnote", text="คำ คำ " + tail)])
        self.assertEqual(block.splitlines()[-1], f"    ส่วนที่ค้นเจอ (บทสรุปย่อ ช่วงท้าย): คำ คำ {tail}")

    def test_unknown_section_gets_a_generic_label(self):
        block = format_context_block([passage(short_text="หลัก")])
        self.assertIn("ส่วนที่ค้นเจอ (คำพิพากษาฉบับเต็ม): ส่วนที่ตรง", block)

    def test_long_headnote_is_clipped_at_a_space(self):
        block = format_context_block([passage(short_text="คำ " * HEADNOTE_CHARS, section="facts")])
        line = block.splitlines()[2]
        self.assertTrue(line.endswith("คำ …"))
        self.assertLessEqual(len(line), len("    บทสรุปย่อของคดี: ") + HEADNOTE_CHARS + 2)

    def test_clip(self):
        self.assertEqual(clip("abc", 5), "abc")
        self.assertEqual(clip("aaaa bbbb", 6), "aaaa …")
        self.assertEqual(clip("x" * 10, 4), "xxxx …")  # no space: hard cut


if __name__ == "__main__":
    unittest.main()
