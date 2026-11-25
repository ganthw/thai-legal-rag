"""
Unit tests for retrieval/law_citations.py: reading statute citations from a
user's text and from a case's `law` field, the citation -> cases index, and
the extra rerank candidates (with fake sparse/dense retrievers).

Run from rag_pipeline/:
    python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from retrieval.law_citations import (LawIndex, cited_candidates, code_matches, parse_citations,  # noqa: E402
                                     parse_law)


class ParseLawTests(unittest.TestCase):
    def test_codes_run_on_without_separator(self):
        self.assertEqual(parse_law("ป.พ.พ. มาตรา 1370,  มาตรา 1382ป.วิ.พ. มาตรา 55,  มาตรา 172 วรรคสอง"),
                         {("ป.พ.พ.", "1370"), ("ป.พ.พ.", "1382"), ("ป.วิ.พ.", "55"), ("ป.วิ.พ.", "172")})

    def test_acts_drop_year_and_keep_slash_numbers(self):
        self.assertEqual(parse_law("พ.ร.บ.ล้มละลาย พ.ศ.2483 มาตรา 90/42 ทวิ วรรคสอง,  มาตรา 130"),
                         {("พ.ร.บ.ล้มละลาย", "90/42"), ("พ.ร.บ.ล้มละลาย", "130")})
        self.assertEqual(parse_law("พ.ร.บ.ป่าไม้มาตรา 11"), {("พ.ร.บ.ป่าไม้", "11")})

    def test_old_penal_code_and_other_laws_are_their_own_codes(self):
        self.assertEqual(parse_law("ป.วิ.อ. มาตรา 28 (2)กฎหมายลักษณะอาญา มาตรา 119"),
                         {("ป.วิ.อ.", "28"), ("กฎหมายลักษณะอาญา", "119")})
        self.assertEqual(parse_law("ป.วิ.พ. มาตรา 55พระธรรมนูญศาลยุติธรรม มาตรา 22"),
                         {("ป.วิ.พ.", "55"), ("พระธรรมนูญศาลยุติธรรม", "22")})

    def test_empty_sections_and_thai_digits(self):
        self.assertEqual(parse_law("ป.ที่ดิน มาตรา ป.พ.พ. มาตรา 1382ป.วิ.พ. มาตรา"), {("ป.พ.พ.", "1382")})
        self.assertEqual(parse_law("ป.อ. มาตรา ๓๔๑"), {("ป.อ.", "341")})
        self.assertEqual(parse_law(""), set())
        self.assertEqual(parse_law(None), set())


class ParseCitationsTests(unittest.TestCase):
    def check(self, text, expected):
        self.assertEqual(parse_citations(text), expected, text)

    def test_code_before_or_after(self):
        self.check("ฉ้อโกงตาม ป.อ. มาตรา 341 ต้องมีองค์ประกอบอะไรบ้าง", [("ป.อ.", "341")])
        self.check("หมิ่นประมาทตามประมวลกฎหมายอาญามาตรา 326", [("ป.อ.", "326")])
        self.check("มาตรา 341 แห่งประมวลกฎหมายอาญา", [("ป.อ.", "341")])
        self.check("ประมวลกฎหมายวิธีพิจารณาความแพ่ง มาตรา 142", [("ป.วิ.พ.", "142")])

    def test_no_code_means_any(self):
        self.check("มาตรา 1382 ครอบครองปรปักษ์", [(None, "1382")])
        self.check("ม.420 ละเมิด", [(None, "420")])

    def test_short_forms_and_lists(self):
        self.check("ป.อ. 288 ฆ่าคนตาย", [("ป.อ.", "288")])
        self.check("ป.อ. มาตรา 341 และ ป.พ.พ. มาตรา 420", [("ป.อ.", "341"), ("ป.พ.พ.", "420")])
        self.check("มาตรา 341, 342 หรือ 343", [(None, "341"), (None, "342"), (None, "343")])
        self.check("อายุความ 10 ปี ตาม ป.พ.พ. มาตรา 193/30", [("ป.พ.พ.", "193/30")])

    def test_acts(self):
        self.check("พ.ร.บ.คุ้มครองแรงงาน มาตรา 118 ค่าชดเชย", [("พ.ร.บ.คุ้มครองแรงงาน", "118")])
        self.check("พรบ คุ้มครองแรงงาน ม. 118", [("พ.ร.บ.คุ้มครองแรงงาน", "118")])
        self.check("พ.ร.บ.คุ้มครองแรงงาน 2541", [])  # a year, not a section

    def test_approximate_numbers_are_left_out(self):
        self.check("มาตรา 340 กว่าๆ เรื่องลักทรัพย์", [])
        self.check("ประมาณมาตรา 340", [])
        self.check("ราวๆ ม.1380 ครอบครองปรปักษ์", [])

    def test_not_a_section(self):
        self.check("เมื่อ 5 ม.ค. 2560 เขาโกงเงิน", [])
        self.check("", [])

    def test_code_matches(self):
        self.assertTrue(code_matches(None, "ป.อ."))
        self.assertTrue(code_matches("ป.อ.", "ป.อ."))
        self.assertFalse(code_matches("ป.อ.", "ป.วิ.อ."))
        self.assertFalse(code_matches("ป.อ.", "กฎหมายลักษณะอาญา"))
        self.assertTrue(code_matches("พ.ร.บ.คุ้มครองแรงงาน", "พ.ร.บ.คุ้มครองแรงงาน"))
        self.assertTrue(code_matches("พ.ร.บ.ยาเสพติด", "พ.ร.บ.ยาเสพติดให้โทษ"))


META = [{"docid": "1", "law": "ป.อ. มาตรา 341"}, {"docid": "1", "law": "ป.อ. มาตรา 341"},
        {"docid": "2", "law": "ป.อ. มาตรา 341,  มาตรา 83"}, {"docid": "3", "law": "ป.วิ.อ. มาตรา 341"},
        {"docid": "4", "law": "ป.พ.พ. มาตรา 420"}]
DOCID_TO_ROWS = {"1": [0, 1], "2": [2], "3": [3], "4": [4]}


class LawIndexTests(unittest.TestCase):
    def setUp(self):
        self.index = LawIndex(META, DOCID_TO_ROWS)

    def test_docids_citing(self):
        self.assertEqual(self.index.docids_citing([("ป.อ.", "341")]), {"1", "2"})
        self.assertEqual(self.index.docids_citing([(None, "341")]), {"1", "2", "3"})
        self.assertEqual(self.index.docids_citing([("ป.อ.", "341"), ("ป.พ.พ.", "420")]), {"1", "2", "4"})
        self.assertEqual(self.index.docids_citing([("ป.อ.", "999")]), set())


class FakeSparse:
    docids = ["1", "2", "3", "4"]
    lexical = np.array([0.1, 0.9, 0.5, 0.3], dtype=np.float32)

    def ranked_docids(self, query, k=1000, keep=None):
        s = np.where(keep, self.lexical, -np.inf)
        order = [i for i in np.argsort(-s) if np.isfinite(s[i])]
        return [self.docids[i] for i in order[:k]]

    def year_keep_mask(self, year_range, doc_year):
        return np.array([doc_year[d] >= year_range[0] for d in self.docids])


class FakeDense:
    def encode_query(self, query):
        return np.zeros((1, 2), dtype=np.float32)

    def best_chunk_for_doc(self, query_emb, docid):
        return {"docid": docid, "case_number": f"{docid}/2560", "text": "t", "score": 0.7}

    def doc_year(self):
        return {"1": 2560, "2": 2540, "3": 2560, "4": 2560}


class Ctx:
    sparse = FakeSparse()
    chunk_dense = FakeDense()


class CitedCandidatesTests(unittest.TestCase):
    def setUp(self):
        self.index = LawIndex(META, DOCID_TO_ROWS)

    def test_best_sparse_match_first_and_marked(self):
        hits = cited_candidates("q", Ctx, self.index, [("ป.อ.", "341")], k=5)
        self.assertEqual([h["docid"] for h in hits], ["2", "1"])
        self.assertTrue(all(h["cited"] and h["score"] == 0.0 for h in hits))

    def test_exclude_k_and_year_range(self):
        self.assertEqual([h["docid"] for h in cited_candidates("q", Ctx, self.index, [("ป.อ.", "341")], k=5,
                                                              exclude={"2"})], ["1"])
        self.assertEqual(len(cited_candidates("q", Ctx, self.index, [(None, "341")], k=1)), 1)
        self.assertEqual([h["docid"] for h in cited_candidates("q", Ctx, self.index, [("ป.อ.", "341")], k=5,
                                                              year_range=(2550, None))], ["1"])

    def test_nothing_cited(self):
        self.assertEqual(cited_candidates("q", Ctx, self.index, [("ป.อ.", "999")], k=5), [])
        self.assertEqual(cited_candidates("q", Ctx, self.index, [("ป.อ.", "341")], k=0), [])


class DropUnaskedSectionsTests(unittest.TestCase):
    def check(self, text, asked, expected):
        from retrieval.law_citations import drop_unasked_sections
        self.assertEqual(drop_unasked_sections(text, asked), expected)

    def test_made_up_section_goes_and_the_rest_stays(self):
        self.check("หมิ่นประมาทตามมาตรา 345 แห่งประมวลกฎหมายอาญาหรือไม่", "โพสต์ว่าร้ายผิดไหม",
                   "หมิ่นประมาทตามประมวลกฎหมายอาญาหรือไม่")
        self.check("ผิดตามมาตรา ๓๔๕ วรรคสองหรือไม่", "ผิดไหม", "ผิดหรือไม่")
        self.check("ป.อ. 345 องค์ประกอบ", "ฉ้อโกง", "ป.อ. องค์ประกอบ")

    def test_asked_section_stays(self):
        self.check("องค์ประกอบ ป.อ. มาตรา 341", "ป.อ. มาตรา ๓๔๑ คืออะไร", "องค์ประกอบ ป.อ. มาตรา 341")
        self.check("ผิดมาตรา 341 และ 345 หรือไม่", "ป.อ. 341", "ผิดมาตรา 341 หรือไม่")
        self.check("มาตราใดบ้างที่เกี่ยวข้อง ฎีกาที่ 52/2567", "ฎีกาที่ 52/2567", "มาตราใดบ้างที่เกี่ยวข้อง ฎีกาที่ 52/2567")


class NormalizeLawNamesTests(unittest.TestCase):
    def test_spellings_of_one_law_come_out_alike(self):
        from retrieval.law_citations import normalize_law_names
        alike = {"".join(normalize_law_names(t).split()) for t in
                 ("ตามประมวลกฎหมายแพ่งและพาณิชย์ มาตรา115", "ตาม ป.พ.พ. ม. ๑๑๕", "ตาม ป.พ.พ. มาตรา 115")}
        self.assertEqual(len(alike), 1)


if __name__ == "__main__":
    unittest.main()
