"""지식 RAG와 장기 기억. 임베딩 모델과 DB는 최초 사용 시 초기화합니다."""
from __future__ import annotations

import re
import json
import uuid
from typing import List
from threading import RLock
from functools import lru_cache
from langchain_core.messages import HumanMessage, SystemMessage
from config import (
    CHROMA_DB_DIR,
    EMBEDDING_DEVICE,
    EMBEDDING_MODEL,
    ORCH_MODEL,
    REVIEW_MODEL,
    ROUTER_MODEL,
)


class LazyResource:
    """Initialize a heavy resource once, on first use rather than module import."""
    def __init__(self, factory):
        self._factory = factory
        self._value = None
        self._lock = RLock()

    def get(self):
        with self._lock:
            if self._value is None:
                self._value = self._factory()
            return self._value

    def __getattr__(self, name):
        return getattr(self.get(), name)


@lru_cache(maxsize=None)
def make_llm(role="orchestrator"):
    from langchain_ollama import ChatOllama
    model = ROUTER_MODEL if role == "router" else REVIEW_MODEL if role == "review" else ORCH_MODEL
    kwargs = dict(model=model, temperature=0.2 if role == "synthesis" else 0.0,
                  keep_alive="30m", reasoning=False, timeout=600)
    if role in {"formatter", "orchestrator", "synthesis"}:
        kwargs["num_predict"] = 4096
    return ChatOllama(**kwargs)


def _make_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL, device=EMBEDDING_DEVICE)


def _make_chroma_client():
    import chromadb
    return chromadb.PersistentClient(path=CHROMA_DB_DIR)


bge_model = LazyResource(_make_embedding_model)
chroma_client = LazyResource(_make_chroma_client)
knowledge_collection = LazyResource(lambda: chroma_client.get_or_create_collection(name="defect_knowledge_base_v2"))
history_collection = LazyResource(lambda: chroma_client.get_or_create_collection(name="past_chat_history"))
judge_llm = LazyResource(lambda: make_llm("judge"))
synthesis_llm = LazyResource(lambda: make_llm("synthesis"))
formatter_llm = LazyResource(lambda: make_llm("formatter"))


def evaluate_turn_for_rag(user_text: str, ai_text: str, task: str) -> bool:
    """
    해당 대화 턴이 RAG DB에 장기 저장할 가치가 있는지 평가합니다.
    """
    # 1. 애초에 저장 가치가 없는 Task는 LLM 호출 없이 바로 커트 (비용/시간 절약)
    if task in ["CHAT", "CATONLY", "SUMMARY", "UNKNOWN"]:
        return False

    # 2. 에러가 발생한 답변 커트
    if ai_text.startswith("ERROR") or "EXCEPTION:" in ai_text or "(상세 분석 중 오류 발생:" in ai_text:
        return False

    system_prompt = """
    당신은 AI 에이전트의 '기억 가치 평가자(Memory Judge)'입니다.
    사용자와 AI의 대화 1턴을 분석하여, 이 대화를 장기 기억(RAG DB)에 저장할 가치가 있는지 판단하세요.

    [저장 가치가 높은 경우 (True)]
    - 시각적 결함을 성공적으로 분석하고 판정(점수, 임계값, 원인 등)을 명확히 제시한 경우.
    - 사용자가 새로운 결함 지식이나 정정 사항을 알려준 경우.

    [저장하면 안 되는 경우 (False)]
    - 사용자의 질문을 AI가 이해하지 못했거나, 엉뚱한 대답을 한 경우.
    - 정보가가 없는 아주 단순하고 짧은 대답.

    반드시 아래 JSON 형식으로만 응답하며, 어떠한 설명이나 'Thinking...' 태그도 출력하지 마십시오.
    {
        "worth_saving": true 또는 false,
        "reason": "판단 근거를 1~2문장으로 짧게 요약"
    }
    """

    user_prompt = f"[Task]: {task}\n[사용자 질의]: {user_text}\n[AI 응답]: {ai_text}"

    try:
        res = judge_llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ])

        raw_output = res.content

        # Thinking 블록 걷어내기 및 JSON 파싱
        cleaned = re.sub(r'<think>.*?</think>', '', raw_output, flags=re.DOTALL).strip()
        json_match = re.search(r'\{.*\}', cleaned, flags=re.DOTALL)

        if json_match:
            parsed = json.loads(json_match.group(0))
            is_worth = parsed.get("worth_saving") is True
            print(f"🧠 [Memory Judge] 판단: {is_worth} (사유: {parsed.get('reason', '')})")
            return is_worth

        return False
    except Exception as e:
        print(f"❌ [Memory Judge] 에러: {e}")
        return False


def search_past_chat_history(query: str, category: str, top_k: int = 2) -> str:
    """
    BGE-M3로 임베딩된 과거 대화 기록(past_chat_history)을 검색하여
    오케스트레이터에게 제공할 컨텍스트 문자열로 반환합니다.
    """
    if not query:
        return ""

    try:
        # 1. 쿼리 벡터화 (BGE-M3 사용)
        vector = bge_model.encode(query, normalize_embeddings=True).tolist()

        # 2. 메타데이터 필터 (현재 카테고리가 명확할 때만 해당 카테고리 내에서 검색)
        where_filter = {"category": category} if category and category != "unknown" else None

        # 3. ChromaDB 검색 수행
        results = history_collection.query(
            query_embeddings=[vector],
            n_results=top_k,
            where=where_filter
        )

        # 4. 결과 조립 (5단계 컨텍스트 템플릿 역할)
        if not results or not results['ids'] or len(results['ids'][0]) == 0:
            return "관련된 과거 대화 기록을 찾지 못했습니다."

        output = f"\n🔎 **[과거 대화 RAG 검색 결과] (검색어: {query})**\n"

        docs = results['documents'][0]
        metas = results['metadatas'][0]
        dists = results['distances'][0]

        for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists)):
            output += (
                f"\n--- 📝 사례 {i+1} (유사도 거리: {dist:.4f}) ---\n"
                f"▪️ 카테고리: {meta.get('category', 'unknown')} | 판정: {meta.get('result', 'unknown')}\n"
                f"▪️ 키워드: {meta.get('keywords', '')}\n"
                f"▪️ 수행 궤적: {meta.get('trajectory', '')}\n"
                f"▪️ 요약 내용:\n{doc}\n"
            )
        return output

    except Exception as e:
        print(f"❌ [RAG 검색 오류]: {e}")
        return f"(RAG 검색 중 오류 발생: {e})"


def save_conversation_turn_for_rag(user_text: str, ai_text: str, chat_id: str, image_paths: List[str] = None,
                                   hint_task: str = "UNKNOWN", hint_category: str = "unknown") -> bool:
    """
    1턴의 대화를 입력받아 Qwen으로 맥락을 독립적으로 포맷팅하고,
    BGE-M3로 임베딩하여 ChromaDB에 실시간 저장합니다.
    """
    import time

    system_prompt = f"""
    당신은 AI 에이전트의 '기억 정리 전문가'입니다.
    사용자와 AI의 대화 1턴을 분석하여, 나중에 다른 AI가 이 기록만 보고도 맥락을 완벽히 이해할 수 있도록 요약하고 정보를 추출하세요.

    [시스템 팩트 (절대 준수)]
    - 이 턴의 실제 작업(Task) 분류: {hint_task} (CLS: 분류, SEG: 세그멘테이션, SUMMARY: 대화 요약/보고서, CHAT: 일상대화)
    - 대상 카테고리: {hint_category}

    [추출 규칙]
    1. 수치 보존: AI 응답에 'Mahalanobis 점수', '임계값', '초과 비율' 등 구체적인 수치가 등장한다면, contextual_summary나 keywords에 반드시 그 수치를 그대로 포함하십시오. 절대 생략하지 마십시오.
    2. 수행 궤적(trajectory) 작성 공식: 절대 임의로 지어내지 말고, [시스템 팩트]의 Task에 따라 아래와 같이만 작성하십시오.
       - Task가 CLS인 경우: ["router", "detectdefect_{hint_category}"]
       - Task가 SEG인 경우: ["router", "segmentdefect_{hint_category}"]
       - Task가 SUMMARY인 경우: ["router", "summarize_conversation_history"]
       - 그 외(CHAT 등): ["router", "chat"]
    3. SUMMARY(보고서) 턴의 특별 처리: Task가 'SUMMARY'라면, 이 턴은 새롭게 검사를 수행한 것이 아니라 '과거의 대화를 요약하여 보고서를 작성한 턴'입니다.
       - contextual_summary에는 반드시 "지금까지의 대화를 바탕으로 보고서를 작성함"이라는 사실을 명시하십시오.
       - result 필드는 과거의 결과에 얽매이지 말고 무조건 "N/A"로 작성하십시오.

    반드시 아래 JSON 형식으로만 응답해야 합니다.
    {{
      "contextual_summary": "이 대화의 맥락과 행위 요약 (수치 포함)",
      "category": "{hint_category}",
      "result": "정상, 불량, 또는 N/A",
      "trajectory": ["공식에 맞춘 궤적 배열"],
      "keywords": ["검색에", "유용한", "수치나", "단어들"]
    }}
    """

    user_prompt = f"[사용자 질의]: {user_text}\n[AI 응답]: {ai_text}"

    # 1. LLM 호출 (포맷팅)
    raw_output = ""
    try:
        res = formatter_llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ])

        raw_output = res.content

        # 1) Thinking 블록 걷어내기 (Gemma 모델 특성 방어)
        cleaned = re.sub(r'<think>.*?</think>', '', raw_output, flags=re.DOTALL).strip()
        cleaned = re.sub(r'Thinking\.\.\..*?\.\.\.done thinking\.', '', cleaned, flags=re.DOTALL).strip()

        # 2) 마크다운(```json) 등이 섞여 있을 것을 대비해 순수 JSON 블록만 추출
        json_match = re.search(r'\{.*\}', cleaned, flags=re.DOTALL)

        if json_match:
            extracted = json.loads(json_match.group(0))
        else:
            # 정규식에 안 걸렸을 경우 최후의 보루로 전체 텍스트 파싱 시도
            extracted = json.loads(cleaned)

    except Exception as e:
        print(f"❌ [RAG Memory] JSON 파싱 실패: {e}")
        # 디버깅을 위해 실패한 원본 텍스트를 출력합니다.
        print(f"--- 모델 원본 출력 ---\n{raw_output}\n--------------------")
        return False

    # 2. BGE-M3 임베딩용 텍스트 (Rich Text) 생성
    trajectory_str = " -> ".join(extracted.get("trajectory", []))
    keywords_str = ", ".join(extracted.get("keywords", []))

    document_to_embed = (
        f"[맥락 요약] {extracted.get('contextual_summary', '')}\n"
        f"[수행 궤적] {trajectory_str}\n"
        f"[판정 결과] {extracted.get('category', 'unknown')} - {extracted.get('result', 'unknown')}\n"
        f"[키워드] {keywords_str}\n"
        f"[원본 질의] {user_text}"
    )

    # 3. ChromaDB 메타데이터 준비 (평탄화)
    img_str = ",".join(image_paths) if image_paths else "none"

    metadata = {
        "chat_id": chat_id,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "image_paths": img_str,
        "category": extracted.get("category", "unknown"),
        "result": extracted.get("result", "unknown"),
        "trajectory": trajectory_str,
        "keywords": keywords_str
    }

    # 4. BGE-M3 벡터 임베딩 및 ChromaDB 저장
    try:
        doc_id = f"mem_{uuid.uuid4().hex[:12]}"
        vector = bge_model.encode(document_to_embed, normalize_embeddings=True).tolist()

        history_collection.add(
            ids=[doc_id],
            embeddings=[vector],
            metadatas=[metadata],
            documents=[document_to_embed]
        )
        print(f"✅ [RAG Memory] 저장 성공: {doc_id} | Category: {metadata['category']}")
        return True
    except Exception as e:
        print(f"❌ [RAG Memory] ChromaDB 저장 실패: {e}")
        return False


def search_similar_defect_cases(description_query: str, category: str, top_k: int = 2) -> str:
    """
    제품 결함에 대한 묘사(description_query)와 카테고리(category)를 입력받아,
    새롭게 구축된 RAG DB(defect_knowledge_base_v2)에서 가장 유사한 결함 사례를 BGE-M3로 검색해 반환합니다.
    """
    if not description_query:
        return "검색할 쿼리(묘사)가 없습니다."

    try:
        # 1. 쿼리 벡터화 (Nomic 대신 BGE-M3 사용!)
        query_vector = bge_model.encode(description_query, normalize_embeddings=True).tolist()

        # 2. 메타데이터 필터링 (카테고리 일치 여부)
        where_filter = {"category": category} if category and category != "unknown" else None

        # 3. ChromaDB 검색 수행
        results = knowledge_collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where=where_filter
        )

        # 검색 결과가 없는 경우
        if not results or not results['ids'] or len(results['ids'][0]) == 0:
            return "유사한 과거 결함 사례를 찾지 못했습니다."

        output = f"\n🔎 **[RAG] 유사 결함 사례 검색 결과 (Query: {description_query[:30]}...)**\n"

        # 4. 결과 포맷팅 (새로운 DB 구조에 맞게 수정)
        docs = results['documents'][0]
        metas = results['metadatas'][0]
        distances = results['distances'][0]

        for i, (doc, meta, dist) in enumerate(zip(docs, metas, distances)):
            defect_types = meta.get('defect_types', '알 수 없음')
            source_image = meta.get('source_image', 'N/A')

            output += (
                f"\n**[사례 {i+1}] 파일명: {source_image}** (유사도 거리: {dist:.4f})\n"
                f"   - 💡 식별된 불량 유형: {defect_types}\n"
                # 핵심: meta 파싱이 아니라, 우리가 Step 1에서 정성껏 만든 마크다운 문서(doc)를 통째로 에이전트에게 줍니다!
                f"   - 📝 상세 분석 내용:\n{doc}\n"
                f"--------------------------------------------------\n"
            )

        return output

    except Exception as e:
        print(f"❌ [RAG 검색 오류]: {e}")
        return f"(RAG 검색 중 오류 발생: {e})"
