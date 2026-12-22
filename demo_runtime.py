"""Portable entry point for reviewed observations and the 1216 analysis stages."""
import argparse
import json
import os
import re
from collections import Counter
from math import sqrt
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent / "demo"
STAGES = ("quality", "cause", "history", "guide")
DEFAULT_MODEL = "gemini-3.1-flash-lite"


def read_json(path):
    return path.read_text(encoding="utf-8")


def load_case(path):
    case = json.loads(read_json(path))
    for key in ("title", "category", "defect_type", "question", "origin"):
        if not isinstance(case.get(key), str) or not case[key].strip():
            raise ValueError(f"Missing field: {key}")
    if case["origin"] not in ("synthetic", "recorded"):
        raise ValueError("Unknown origin")
    return case


def observation(case, question):
    from troubleshooting import sample_from_turn
    if not question.strip() or len(question) > 600 or any(
        re.match(r"^\s*(실측|결함 유형)\s*[:：]", line) for line in question.splitlines()
    ):
        raise ValueError("질문만 입력해 주세요. 실측과 결함 유형은 선택한 사례에서 가져옵니다.")
    measurement = case.get("measurement")
    fields = f"\n실측: {measurement}" if measurement else ""
    return sample_from_turn(case["category"], case["defect_type"], question + fields, None)


def replay(case):
    saved = case.get("replay", {})
    if not saved.get("report") or [s["role"] for s in saved.get("steps", [])] != list(STAGES):
        raise ValueError("저장된 분석 결과가 없는 사례입니다.")
    return saved


class Gemini:
    """Only text from the selected observation and retrieved evidence is sent."""
    def __init__(self, key, model):
        if not key.strip() or not re.fullmatch(r"[a-zA-Z0-9._-]+", model):
            raise ValueError("Gemini API 키와 모델 이름을 확인해 주세요.")
        self.key, self.model = key.strip(), model

    def invoke(self, messages):
        import requests
        body = {
            "systemInstruction": {"parts": [{"text": messages[0].content}]},
            "contents": [{"role": "user", "parts": [{"text": m.content} for m in messages[1:]]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
        }
        try:
            response = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
                headers={"x-goog-api-key": self.key}, json=body, timeout=(8, 75),
                allow_redirects=False,
            )
        except requests.RequestException:
            raise RuntimeError("Gemini 연결에 실패했어요. 네트워크를 확인해 주세요.") from None
        if response.status_code != 200:
            hint = {429: "사용량 한도를 확인해 주세요.", 404: "모델 이름을 확인해 주세요.",
                    403: "API 권한을 확인해 주세요.", 400: "키와 요청 설정을 확인해 주세요."}
            raise RuntimeError(f"Gemini HTTP {response.status_code} · " +
                               hint.get(response.status_code, "잠시 후 다시 실행해 주세요."))
        try:
            parts = response.json()["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise RuntimeError("Gemini 응답에서 분석 결과를 읽지 못했어요.") from None
        return SimpleNamespace(content=text)


class LocalSearch:
    """Cosine retrieval over character bigrams in a small curated JSON corpus."""
    def __init__(self, docs):
        self.docs = docs

    @staticmethod
    def vector(text):
        s = re.sub(r"\s+", "", text.casefold())
        counts = Counter(s[i:i+2] for i in range(len(s)-1))
        norm = sqrt(sum(v*v for v in counts.values())) or 1
        return {k: v/norm for k, v in counts.items()}

    def search(self, query, where):
        filters = {k: v for clause in where["$and"] for k, v in clause.items()}
        choices = [d for d in self.docs if all(d.get(k) == v for k, v in filters.items())]
        if not choices:
            return {"documents": [[]]}
        q = self.vector(query)
        def similarity(doc):
            return sum(q.get(k, 0)*v for k, v in self.vector(doc["text"]).items())
        doc = max(choices, key=similarity)
        return {"documents": [[doc["text"]]], "ids": [[doc["id"]]],
                "metadatas": [[{k: doc[k] for k in ("category", "defect_type", "doc_type")}]],
                "distances": [[1 - similarity(doc)]]}


def resources(model, db=None):
    args = dict(formatter_llm=model, synthesis_llm=model)
    if db:
        import chromadb
        from sentence_transformers import SentenceTransformer
        path = Path(db).expanduser().resolve()
        if not (path / "chroma.sqlite3").is_file():
            raise ValueError("검토한 ChromaDB 사본을 지정해 주세요.")
        collection = chromadb.PersistentClient(path=str(path)).get_collection("defect_knowledge_base_v2")
        if collection.count() == 0:
            raise ValueError("지식 컬렉션이 비어 있어요.")
        return SimpleNamespace(**args, knowledge_collection=collection,
                               bge_model=SentenceTransformer("BAAI/bge-m3", device="cpu"))
    docs = json.loads(read_json(ROOT / "knowledge.json"))
    return SimpleNamespace(**args, search=LocalSearch(docs).search)


def analyze(case, question, model, db=None, progress=None):
    from troubleshooting import run_troubleshooting
    steps = []
    def collect(role, text, source):
        steps.append(dict(role=role, text=text, source=source))
        if progress:
            progress(role)
    sample = observation(case, question)
    report, info = run_troubleshooting(sample, resources=resources(model, db), progress=collect)
    for step in steps:
        step["source_id"] = info["documents"][step["role"]]
    return dict(steps=steps, report=report, grade=info["grade"], calls=info["calls"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--provider", choices=("replay", "ollama", "gemini"), default="replay")
    parser.add_argument("--save", type=Path, help="Save a new review copy including retrieved text")
    args = parser.parse_args()
    case = load_case(args.case)
    if args.provider == "replay":
        result = replay(case)
    else:
        if args.provider == "ollama":
            from langchain_ollama import ChatOllama
            model = ChatOllama(model=os.getenv("VISA_ORCH_MODEL", "gemma4:26b"), temperature=0)
        else:
            model = Gemini(os.getenv("GEMINI_API_KEY", ""), os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
        result = analyze(case, case["question"], model, os.getenv("DEMO_CHROMA_DIR"))
        case.update(replay=result, provider=args.provider)
    print(result["report"])
    if args.save:
        with args.save.open("x", encoding="utf-8") as out:
            json.dump(case, out, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
