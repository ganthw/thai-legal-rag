"""
Unit tests for comparing a case file with precedents
(generation/case_analysis.py): packing the case's chunks into map batches,
the map-reduce summary (one batch skips the map; a failed map call is
skipped, a failed reduce raises), the search queries, and the comparison
prompt. The LLM is a fake.

Run from rag_pipeline/:
    python -m unittest discover -s tests -v
"""
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from generation import case_analysis as ca  # noqa: E402


def chunk(text, filename="คำฟ้อง.pdf", page=1):
    return {"filename": filename, "page": page, "text": text}


class FakeLLM:
    """llm_json stand-in: answers by which prompt it got, records the calls."""

    def __init__(self, summary=None, fail_parts=()):
        self.calls = []
        self.summary = summary if summary is not None else {"case_type": "แพ่ง - เช่าซื้อ", "facts": "จำเลยค้างค่าเช่าซื้อสามงวด",
                                   "issues": ["ผู้เช่าซื้อผิดนัดสามงวดติดกัน ผู้ให้เช่าซื้อบอกเลิกสัญญาได้หรือไม่"],
                                   "laws": ["ป.พ.พ. มาตรา 574"]}
        self.fail_parts = fail_parts
        self._lock = threading.Lock()

    def __call__(self, prompt, max_tokens, source):
        with self._lock:
            self.calls.append((source, max_tokens, prompt))
        if source == "case_map":
            part = int(prompt.split("ช่วงที่ ")[1].split(" ")[0])
            if part in self.fail_parts:
                raise RuntimeError("bad JSON")
            return {"facts": [f"ข้อเท็จจริงช่วง {part}"], "claims": [], "issues": [f"ประเด็นช่วง {part}"], "laws": []}
        return self.summary


class BatchesTests(unittest.TestCase):
    def test_packs_chunks_with_their_source(self):
        texts, truncated = ca.batches([chunk("ก" * 100), chunk("ข" * 100, page=2), chunk("ค" * 100, "พยาน.pdf", None)],
                                      map_chars=250)
        self.assertFalse(truncated)
        self.assertEqual(len(texts), 2)
        self.assertIn("[คำฟ้อง.pdf หน้า 1]", texts[0])
        self.assertIn("[คำฟ้อง.pdf หน้า 2]", texts[0])
        self.assertTrue(texts[1].startswith("[พยาน.pdf]\n"))

    def test_too_long_a_case_keeps_its_start_and_end_and_says_so(self):
        letters = "กขคงจฉชซฌญ"
        texts, truncated = ca.batches([chunk(x * 100) for x in letters], map_chars=150, max_batches=3)
        self.assertTrue(truncated)
        self.assertEqual([t[-1] for t in texts], ["ก", "ข", "ญ"])  # the conclusion at the end is read

    def test_exactly_max_batches_is_not_truncated(self):
        texts, truncated = ca.batches([chunk("ก" * 100) for _ in range(3)], map_chars=150, max_batches=3)
        self.assertEqual((len(texts), truncated), (3, False))


class SummarizeTests(unittest.TestCase):
    def test_one_batch_goes_straight_to_the_summary(self):
        llm = FakeLLM()
        summary = ca.summarize(["เอกสารสั้น"], llm)
        self.assertEqual([c[0] for c in llm.calls], ["case_summary"])
        self.assertIn("เอกสารสั้น", llm.calls[0][2])
        self.assertEqual(summary["laws"], ["ป.พ.พ. มาตรา 574"])

    def test_map_then_reduce_with_progress(self):
        llm, progress = FakeLLM(), []
        ca.summarize(["ส่วนหนึ่ง", "ส่วนสอง", "ส่วนสาม"], llm, on_progress=lambda d, n: progress.append((d, n)))
        sources = [c[0] for c in llm.calls]
        self.assertEqual(sorted(sources[:3]), ["case_map"] * 3)
        self.assertEqual(sources[3], "case_summary")
        self.assertEqual(progress, [(1, 3), (2, 3), (3, 3)])
        reduce_prompt = llm.calls[3][2]
        for part in (1, 2, 3):  # every note reaches the reduce, in order
            self.assertIn(f"บันทึกช่วงที่ {part}:", reduce_prompt)
        self.assertLess(reduce_prompt.index("บันทึกช่วงที่ 1"), reduce_prompt.index("บันทึกช่วงที่ 3"))

    def test_a_failed_map_call_is_skipped(self):
        llm = FakeLLM(fail_parts=(2,))
        ca.summarize(["ก", "ข", "ค"], llm)
        reduce_prompt = llm.calls[-1][2]
        self.assertIn("บันทึกช่วงที่ 1:", reduce_prompt)
        self.assertNotIn("บันทึกช่วงที่ 2:", reduce_prompt)

    def test_every_map_call_failing_raises(self):
        with self.assertRaises(RuntimeError):
            ca.summarize(["ก", "ข"], FakeLLM(fail_parts=(1, 2)))

    def test_summary_fields_are_cleaned(self):
        llm = FakeLLM(summary={"case_type": " อาญา ", "facts": "ข้อเท็จจริง", "issues": "ประเด็นเดียว",
                               "laws": [1, " มาตรา 334 ", ""]})
        s = ca.summarize(["x"], llm)
        self.assertEqual(s, {"case_type": "อาญา", "facts": "ข้อเท็จจริง", "issues": ["ประเด็นเดียว"],
                             "laws": ["มาตรา 334"]})
        many = FakeLLM(summary={"facts": "f", "issues": [f"ประเด็น {i}" for i in range(9)]})
        self.assertEqual(len(ca.summarize(["x"], many)["issues"]), ca.MAX_ISSUE_QUERIES)

    def test_contract_clauses_are_not_laws(self):
        llm = FakeLLM(summary={"facts": "f", "issues": ["i"],
                               "laws": ["สัญญาเช่าซื้อ มาตรา 12", "ป.พ.พ. มาตรา 574", "มาตรา 686", "พ.ร.บ.สัญญาไม่เป็นธรรม มาตรา 4"]})
        self.assertEqual(ca.summarize(["x"], llm)["laws"], ["ป.พ.พ. มาตรา 574", "มาตรา 686", "พ.ร.บ.สัญญาไม่เป็นธรรม มาตรา 4"])

    def test_unusable_summary_raises(self):
        for bad in ({}, {"case_type": "แพ่ง"}, ["not", "a", "dict"]):
            with self.assertRaises(RuntimeError):
                ca.summarize(["x"], FakeLLM(summary=bad))

    def test_no_text(self):
        with self.assertRaises(ValueError):
            ca.summarize([], FakeLLM())


class QueriesAndPromptTests(unittest.TestCase):
    def setUp(self):
        self.summary = {"case_type": "แพ่ง - เช่าซื้อ", "facts": "ผู้เช่าซื้อค้างชำระ " * 100,
                        "issues": ["ประเด็นหนึ่ง", "ประเด็นสอง"], "laws": ["มาตรา 574"]}

    def test_issues_then_a_capped_facts_query(self):
        queries = ca.search_queries(self.summary)
        self.assertEqual(queries[:2], ["ประเด็นหนึ่ง", "ประเด็นสอง"])
        self.assertTrue(queries[2].startswith("แพ่ง - เช่าซื้อ ผู้เช่าซื้อค้างชำระ"))
        self.assertLessEqual(len(queries[2]), len("แพ่ง - เช่าซื้อ ") + ca.FACTS_QUERY_CHARS)
        self.assertEqual(ca.search_queries({"case_type": "", "facts": "", "issues": ["x"], "laws": []}), ["x"])

    def test_compare_prompt_has_the_summary_and_each_precedent(self):
        passages = [{"case_number": "1234/2560", "year": 2560, "law": "มาตรา 574", "short_text": "หลักกฎหมายเรื่องเช่าซื้อ",
                     "text": "ส่วนที่ค้นเจอในคำพิพากษา"},
                    {"case_number": "99/2550", "year": 2550, "law": "", "short_text": "",
                     "text": "ข้อความที่ตรง"}]
        prompt, outlook = ca.build_compare_prompts(self.summary, passages)
        self.assertIn("## ฎีกาที่ใกล้เคียง", prompt)
        self.assertNotIn("## แนวโน้มต่อสำนวนนี้", prompt)  # the second call writes that, after reading the first
        second = outlook("### [1] ฎีกาที่ 1234/2560 ตรงประเด็น")
        self.assertIn("### [1] ฎีกาที่ 1234/2560 ตรงประเด็น", second)
        self.assertIn("## แนวโน้มต่อสำนวนนี้", second)
        self.assertIn("[2] คำพิพากษาศาลฎีกาที่ 99/2550", second)  # same precedents in front of it
        self.assertNotIn("{", second.replace("{{", ""))
        self.assertIn("1. ประเด็นหนึ่ง", prompt)
        self.assertIn("[1] คำพิพากษาศาลฎีกาที่ 1234/2560 (2560)", prompt)
        self.assertIn("สาระสำคัญ: หลักกฎหมายเรื่องเช่าซื้อ", prompt)
        self.assertIn("ส่วนที่ตรงกับสำนวน: ส่วนที่ค้นเจอในคำพิพากษา", prompt)
        self.assertIn("[2] คำพิพากษาศาลฎีกาที่ 99/2550", prompt)
        self.assertNotIn("{", prompt.replace("{{", ""))  # every placeholder filled

    def test_interleave_gives_every_issue_its_best_first(self):
        def hits(*numbers):
            return [{"case_number": n} for n in numbers]
        per_query = [hits("a1", "a2", "a3", "a4"), hits("b1", "a1", "b2"), hits(), hits("c1")]
        self.assertEqual([p["case_number"] for p in ca.interleave(per_query, 5)], ["a1", "b1", "c1", "a2", "a3"])
        self.assertEqual([p["case_number"] for p in ca.interleave(per_query, 2)], ["a1", "b1"])
        self.assertEqual([p["case_number"] for p in ca.interleave(per_query, 20)],
                         ["a1", "b1", "c1", "a2", "a3", "b2", "a4"])  # a1 only once
        self.assertEqual(ca.interleave([], 5), [])

    def test_matched_text_already_in_the_headnote_is_not_repeated(self):
        p = {"case_number": "1/2560", "year": 2560, "short_text": "หลักกฎหมาย ยาวพอสมควร", "text": "หลักกฎหมาย ยาวพอสมควร"}
        self.assertNotIn("ส่วนที่ตรงกับสำนวน", ca.format_precedents([p]))


if __name__ == "__main__":
    unittest.main()
