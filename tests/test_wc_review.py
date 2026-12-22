"""Unit test for review keyword parsing."""
import unittest
from winclip_adapt.wc_review import parse

D, N = True, False
CASES = [
    # (입력, 시스템 판정, 기대 action, 기대 label)
    ("맞아", D, "store", D), ("응", N, "store", N), ("네 맞습니다", D, "store", D), ("ㅇㅇ", N, "store", N),
    ("ok", D, "store", D),
    ("아니", D, "store", N), ("틀렸어", N, "store", D), ("아냐", N, "store", D), ("오판이야", D, "store", N),
    ("정상이야", D, "store", N), ("결함이야", N, "store", D), ("불량 맞아", N, "store", D),
    ("아니 정상이야", D, "store", N), ("아니 결함이야", N, "store", D),
    ("결함 아니야", D, "store", N), ("정상 아님", N, "store", D), ("이상 없어", D, "store", N),
    ("멀쩡한데", D, "store", N), ("깨졌어", N, "store", D),
    ("저장하지 마", D, "skip", None), ("패스", N, "skip", None), ("모르겠어", D, "skip", None),
    ("왜 결함이야?", D, "explain", None), ("어디가 이상해", D, "explain", None), ("이유가 뭐야", N, "explain", None),
    ("음...", D, "unknown", None), ("", D, "unknown", None), ("맞아", None, "unknown", None),
]

class TestReviewParsing(unittest.TestCase):
    def test_cases(self):
        for text, pred, action, label in CASES:
            with self.subTest(text=text, prediction=pred):
                got = parse(text, pred)
                self.assertEqual(got[0], action)
                if action == "store":
                    self.assertEqual(got[1], label)


if __name__ == "__main__":
    unittest.main()
