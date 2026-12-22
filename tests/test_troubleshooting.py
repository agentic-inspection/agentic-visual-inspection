"""Network-free tests using the actual graph, checkpoint, tools and public stream."""
import json
import unittest
from contextlib import ExitStack
from unittest.mock import patch, Mock
from types import SimpleNamespace

import new_agent_1216 as api
import agent_nodes as nodes
import vision
import rag
import troubleshooting as live
from troubleshooting import group_cause, units

DOCS = {
    "quality_standard": "* **Critical:**\n - 기준: 길이 10 px 이상\n - 조치: 즉시 조치 A",
    "process_manual": "연관 설비 명칭: 설비 Z\n## 불량 발생 물리적 메커니즘\n조건 A\n### 작용\n작용 B\n결과 C\n## 기타\n제외",
    "history_log": "2025년 기록\n작업 미완료",
    "engineer_guide": "연관 불량 유형: cut\n해당 확정 원인일 때 적용\n1. 단계 가\n2. 단계 나\n3. 단계 다\n4. 최종 확인",
}
BODY = "조건 A\n작용 B\n결과 C"
IDS = ["C001", "C_MECHANISM"]
FINAL = dict(cause_ids=IDS[::-1], history_ids=["H001", "H002"], include_sop=True)
RESPONSES = [dict(grade="Critical", basis="길이 12 px", unconfirmed_conditions=[]),
             dict(source_ids=IDS), dict(relevance="related", source_ids=FINAL["history_ids"]),
             dict(status="conditional"), FINAL]
QUESTION = "원인과 조치를 알려줘\n실측: 길이 12 px"


class Fake:
    def __init__(self):
        self.queries, self.prompts, self.filters = [], [], []
        self.responses = list(RESPONSES)
        self.bge_model = self.knowledge_collection = self.formatter_llm = self.synthesis_llm = self

    def encode(self, query, normalize_embeddings):
        assert normalize_embeddings
        self.queries.append(query)
        return SimpleNamespace(tolist=lambda: [0.5])

    def query(self, query_embeddings, n_results, where, include):
        self.filters.append(where)
        clauses = where["$and"]
        doc = clauses[0]["doc_type"]
        assert n_results == 1 and clauses[1] == {"category": "hazelnut"}
        if doc == "engineer_guide" and len(clauses) == 3:
            return {"documents": [[]]}
        meta = dict(category="hazelnut")
        if doc != "engineer_guide":
            meta["defect_type"] = "cut"
        return dict(documents=[[DOCS[doc]]], metadatas=[[meta]], distances=[[0.1]], ids=[[doc]])

    def invoke(self, messages):
        self.prompts.append([m.content for m in messages])
        return nodes.AIMessage(content=json.dumps(self.responses.pop(0), ensure_ascii=False))


class Graph(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        def replace(obj, key, value):
            stack.enter_context(patch.object(obj, key, value))
        self.fake = Fake()
        self.defect = True
        self.label = "cut"
        self.task = "TROUBLESHOOT"
        adapter = vision.DSMVTecAdapter()
        def classify(category, imagepath):
            vision.current_context().defect_type = self.label
            return vision.format_cls_report(category, imagepath, self.defect,
                ["분류 신뢰도: 0.975", "이상점수: 0.88", "💡 **[AI 상세 분석 리포트]**", "길이 99 mm"])
        adapter.list_categories = lambda: ["hazelnut"]
        adapter.run_cls = classify
        replace(vision, "DATASET_ADAPTERS", {"ds-mvtec": adapter})
        replace(vision, "initialize_classifiers", lambda: None)
        replace(vision, "refresh_catalog", lambda: None)
        replace(nodes, "router_llm", SimpleNamespace(invoke=lambda _: nodes.AIMessage(content=json.dumps({"task": self.task}))))
        replace(nodes, "orchestrator_llm", Mock(invoke=Mock(return_value=nodes.AIMessage(content="일반 응답"))))
        replace(nodes, "review_final_text", Mock(return_value="[VERDICT]\nREVISE\n[SAFE_ANSWER]\n수정됨"))
        replace(rag, "synthesis_llm", self.fake)
        for attr in ("bge_model", "knowledge_collection", "formatter_llm"):
            replace(rag, attr, self.fake)
        rt = api.AgentRuntime()
        rt.seed_messages = lambda *_: []
        replace(api, "_RUNTIME", rt)

    def turn(self, question=QUESTION):
        req = api.AnalysisRequest(question, ["fake.png"], forcecategory="ds-mvtec/hazelnut",
                                  chat_id="test", review_on=True)
        events = list(api.stream_analysis(req))
        self.events = [e.data for e in events if e.kind == "expert"]
        return events[-1].data["result"].as_dict()

    def test_pipeline(self):
        r = self.turn()
        self.assertEqual([e["role"] for e in self.events], ["quality", "cause", "history", "guide"])
        for e in self.events:
            self.assertIsInstance(e["text"], str)
            self.assertEqual(e["text"], r["experts"][e["role"]]["text"])
            self.assertTrue(e["rag_doc"])
        self.assertEqual(r["troubleshoot_d"]["calls"], ["quality", "cause", "history", "guide", "final"])
        self.assertEqual([len(f["$and"]) for f in self.fake.filters], [3,3,2,3,2])
        for q in self.fake.queries[2:]:
            self.assertIn(BODY, q)
            self.assertIn("설비 Z", q)
        for msg in self.fake.prompts[2:]:
            self.assertIn(BODY.replace("\n", "\\n"), msg[1])
        for part in [BODY, "설비 Z", "즉시 조치 A", "작업 미완료", "해당 확정 원인일 때 적용", "1. 단계 가\n2. 단계 나\n3. 단계 다\n4. 최종 확인"]:
            self.assertIn(part, r["finaltext"])
        self.assertNotIn("제외", r["finaltext"])
        self.assertEqual(r["review_verdict"], "SKIPPED_4D")
        nodes.review_final_text.assert_not_called()
        nodes.orchestrator_llm.invoke.assert_not_called()
        json.dumps(r)
        self.label = None
        second = self.turn("다음 사진")
        self.assertEqual(second["troubleshoot_d"]["status"], "needs_input")
        self.assertFalse(second["experts"]["cause"]["text"])
        self.assertNotIn(BODY, second["finaltext"])
        self.assertEqual(len(self.fake.prompts), 5)
        self.defect = False
        third = self.turn()
        self.assertNotIn("troubleshoot_d", third)
        nodes.review_final_text.assert_called_once()

    def test_no_measurement(self):
        r = self.turn("점수가 0.975인가요? 원인 분석")
        for value in ["0.975", "0.88", "99 mm"]:
            self.assertNotIn(value, self.fake.queries[0])
        self.assertEqual(r["troubleshoot_d"]["grade"], "Unknown")
        self.assertNotIn("즉시 조치 A", r["finaltext"])

    def test_retry(self):
        self.fake.responses.insert(1, dict(source_ids=["C001"]))
        r = self.turn()
        self.assertEqual(r["troubleshoot_d"]["calls"].count("cause"), 2)
        self.assertIn(BODY, r["finaltext"])

    def test_failed_selector(self):
        self.fake.responses[-1:] = [dict(FINAL, cause_ids=["C001"]), dict(FINAL, include_sop=False)]
        with self.assertLogs(level="ERROR"):
            r = self.turn()
        self.assertTrue(r["error"])
        self.assertEqual(r["troubleshoot_d"]["status"], "failed")
        self.assertNotIn("즉시 조치 A", r["finaltext"])
        nodes.review_final_text.assert_not_called()

    def test_failed_search(self):
        self.fake.query = Mock(side_effect=RuntimeError("offline"))
        with self.assertLogs(level="ERROR"):
            self.assertTrue(self.turn()["error"])
        self.assertEqual(self.fake.prompts, [])

    def test_cls(self):
        self.task = "CLS"
        r = self.turn()
        self.assertNotIn("troubleshoot_d", r)
        self.assertFalse(self.fake.prompts)

    def test_manual_label(self):
        self.label = None
        self.assertEqual(self.turn(QUESTION + "\n결함 유형: cut")["troubleshoot_d"]["grade"], "Critical")

    def test_visa(self):
        adapter = vision.VisAAdapter()
        adapter.list_categories = lambda: ["hazelnut"]
        adapter.supports_seg = lambda _: False
        def classify(category, path):
            return vision.format_cls_report(category, path, True, ["점수: 0.98"])
        with patch.object(vision, "DATASET_ADAPTERS", {"visa": adapter}), \
             patch.object(vision, "run_cls_inference", classify), \
             patch.object(nodes, "generate_visual_description") as vlm:
            api._RUNTIME.refresh_tools()
            r = api.runagent_for_streamlit(QUESTION + "\n결함 유형: cut", "test.png",
                                           forcecategory="visa/hazelnut", explain_on=True)
            vlm.assert_not_called()
            self.assertIn(BODY, r["finaltext"])
            self.assertNotIn("0.98", self.fake.queries[0])

    def test_real_cls_adapter(self):
        with vision.request_context(), patch.object(vision, "predict_dsmvtec_defect",
                return_value=("hazelnut", .94, "hazelnut__cut", False, .2)):
            vision.run_dsmvtec_cls("hazelnut", __file__)
            self.assertEqual(vision.current_context().defect_type, "cut")
            self.assertTrue(vision.current_context().is_defect)

    def test_guards(self):
        for label, question, allow in [(None, "결함 유형: cut", False), ("cut", "결함 유형: crack", True),
                                        ("cut", "실측: 이상점수 0.98", True)]:
            with self.assertRaises(live.NeedInput):
                live.sample_from_turn("hazelnut", label, question, None, allow)
        for doc in ["연관 설비 명칭: Z", "## 불량 발생 물리적 메커니즘\n작용 B"]:
            with self.assertRaises(ValueError):
                group_cause(doc, units(doc, "C"))


if __name__ == "__main__":
    unittest.main()
