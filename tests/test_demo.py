import json
import os
import unittest
from unittest.mock import Mock, patch

from demo_runtime import ROOT, Gemini, analyze, load_case, replay


def example(name="12"):
    return load_case(ROOT / "cases" / f"cut-{name}.json")


def responses():
    causes, history = ["C001", "C_MECHANISM"], ["H001", "H002"]
    for item in [dict(grade="Critical", basis="길이 12 px", unconfirmed_conditions=[]),
                 dict(source_ids=causes), dict(relevance="related", source_ids=history),
                 dict(status="conditional"), dict(cause_ids=causes, history_ids=history, include_sop=True)]:
        response = Mock(status_code=200)
        response.json.return_value = {"candidates": [{"content": {"parts": [{"text": json.dumps(item)}]}}]}
        yield response


class DemoTests(unittest.TestCase):
    @patch("requests.post", side_effect=AssertionError)
    def test_replay(self, post):
        for name, grade in [("12", "Critical"), ("6", "Minor"), ("unknown", "Unknown")]:
            self.assertEqual(replay(example(name))["grade"], grade)
        post.assert_not_called()

    @patch("requests.post")
    def test_hybrid(self, post):
        post.side_effect = responses()
        result = analyze(example(), "점검 근거는?", Gemini("test-only", "test"))
        self.assertEqual(post.call_count, 5)
        self.assertIn("점검 근거는?", str(post.call_args.kwargs["json"]))
        self.assertEqual([s["source_id"] for s in result["steps"]], ["QC-01", "PROC-01", "LOG-01", "SOP-01"])
        self.assertNotIn("test-only", json.dumps(result))
        self.assertEqual(result["grade"], "Critical")

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            Gemini("", "test")
        with self.assertRaises(ValueError):
            analyze(example(), "질문\n실측: 길이 99 px", None)

    @patch("requests.post")
    def test_quota_error(self, post):
        post.return_value.status_code = 429
        with self.assertRaisesRegex(RuntimeError, "429"):
            analyze(example(), "점검?", Gemini("test-only", "test"))
        post.assert_called_once()

    @patch.dict(os.environ, {"GEMINI_API_KEY": "", "DEMO_CHROMA_DIR": ""})
    @patch("requests.post")
    def test_ui(self, post):
        from streamlit.testing.v1 import AppTest
        ui = AppTest.from_file(str(ROOT.parent / "demo_app.py"), default_timeout=15).run()
        ui.button(key="classify").click().run()
        self.assertIn("31.9059", ui.session_state.messages[-1]["content"])
        ui.button(key="segment").click().run()
        ui.slider[0].set_value(.8).run()
        self.assertFalse(ui.exception)
        ui.selectbox[0].select("cut-unknown").run()
        ui.button(key="analyze").click().run()
        self.assertIn("Unknown", ui.session_state.messages[-1]["content"])
        self.assertEqual(len(ui.tabs), 5)
        ui.radio[1].set_value("Hybrid").run()
        self.assertTrue(ui.button(key="analyze").disabled)
        post.assert_not_called()
        post.side_effect = responses()
        ui.selectbox[0].select("cut-12").run()
        ui.text_input[-1].set_value("fake").run()
        ui.checkbox[0].check().run()
        ui.button(key="analyze").click().run()
        ui.run()
        self.assertFalse(ui.exception)
        self.assertIn("Critical", ui.session_state.messages[-1]["content"])
        self.assertEqual(post.call_count, 5)
        next(b for b in ui.button if "New chat" in b.label).click().run()
        self.assertEqual(len(ui.session_state.messages), 1)
        self.assertFalse(ui.tabs)
        next(b for b in ui.button if "첨부한" in b.label).click().run()
        self.assertEqual(len(ui.tabs), 5)
        self.assertEqual(post.call_count, 5)

    @patch("streamlit.segmented_control", return_value="적응형")
    def test_review(self, _):
        from streamlit.testing.v1 import AppTest
        ui = AppTest.from_file(str(ROOT.parent / "demo_app.py"), default_timeout=15).run()
        ui.button(key="wc_run").click().run()
        next(b for b in ui.button if "위치 검수" in b.label).click().run()
        self.assertEqual(len(ui.checkbox), 6)
        ui.checkbox[1].check().run()
        next(b for b in ui.button if "영역으로 저장" in b.label).click().run()
        self.assertFalse(ui.exception)
        self.assertIn("1.91", ui.session_state.messages[-1]["content"])
