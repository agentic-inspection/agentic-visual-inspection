"""라우팅·도구 선택·검수. 실행 그래프는 new_agent가 조립합니다."""
from __future__ import annotations

import os
import sys
import json
import re
import uuid
import base64
from typing import Optional, List, Dict, Any, TypedDict, Annotated
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import add_messages
from chat_0327 import ChatHistoryManager
from config import (
    ENABLE_MVTEC3D,
)
import vision
import rag

vlm_model = rag.LazyResource(lambda: rag.make_llm("vlm"))
router_llm = rag.LazyResource(lambda: rag.make_llm("router"))
orchestrator_llm = rag.LazyResource(lambda: rag.make_llm("orchestrator"))
review_llm = rag.LazyResource(lambda: rag.make_llm("review"))


class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    chat_id: Optional[str]
    artifacts: Optional[Dict[str, Any]]
    execution_error: Optional[str]
    troubleshooting_result: Optional[Dict[str, Any]]
    allow_item_fields: bool

    # Router outputs
    routertask: str
    routerimagepath: Optional[str]
    routerimagepaths: Optional[List[str]]   # 한 제품의 여러 뷰(Real-IAD 5뷰). 1장이면 [routerimagepath]
    routerpointcloud: Optional[str]
    routercategory: Optional[str]
    routercategoryconf: Optional[float]
    routerllmraw: Optional[str]
    routercategory_pred: Optional[str]
    routercategoryconf_pred: Optional[float]
    routercategory_mismatch: Optional[bool]
    routerdatasetsource: Optional[str]
    routerdatasetsourceconf: Optional[float]
    # [임시] resolve_category 결과를 담는 파생 필드
    toolcategory: Optional[str]
    defecthint: Optional[str]
    routerproductid: Optional[str]   # "source/category" (예: realiad/zipper). 제품의 단일 식별자
    routernotice: Optional[str]      # 답변 끝에 덧붙일 안내 (예: 트러블슈팅 미지원)

    lastclsisdefect: Optional[bool]   # ← 신규: CLS 도구가 반환한 판정(불량 여부)을 구조화해서 보관

    # RAG 관련 필드
    needs_history_rag: Optional[bool]
    search_query: Optional[str]

    # UI injection (force category)
    forcecategory: Optional[str]

    # explain mode
    explain_on: Optional[bool]

    # 트러블 슈팅 관련 필드
    quality_verdict: Optional[str]    # 품질 검사 에이전트의 기록
    cause_analysis: Optional[str]     # 원인 분석 에이전트의 기록
    history_check: Optional[str]      # 이력 조회 에이전트의 기록
    action_plan: Optional[str]        # 조치 계획 에이전트의 기록

    # 트러블 슈팅 실시간 RAG 원문 전달용 필드
    quality_rag_doc: Optional[str]
    cause_rag_doc: Optional[str]
    history_rag_doc: Optional[str]
    guide_rag_doc: Optional[str]


def clean_llm_text(raw_text: Optional[str], fallback: str = "", label: str = "") -> str:
    """thinking 트레이스를 걷어내고, 정리 후 실질 내용이 없으면 fallback을 반환한다.
    num_predict 한도에 걸려 <think>...</think> 이후 답변이 거의/전혀 안 나온 경우를 방어."""
    raw_text = raw_text or ""
    cleaned = re.sub(r'<think>.*?</think>', '', raw_text, flags=re.DOTALL).strip()
    cleaned = re.sub(r'Thinking\.\.\..*?\.\.\.done thinking\.', '', cleaned, flags=re.DOTALL).strip()

    # 정리 후 실질 내용이 너무 짧으면(이모지 한두 글자 등) 잘린 것으로 간주
    if len(cleaned) < 5:
        print(f"⚠️ [{label or 'LLM'}] 응답이 잘렸습니다 (원본 {len(raw_text)}자 → 정리 후 {len(cleaned)}자: {cleaned!r})", file=sys.stderr)
        return fallback
    return cleaned


def encode_image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def generate_visual_description(imagepath: str) -> str:
    """
    이미지를 입력받아 VLM(gemma4:26b)을 통해 외관 및 결함 특징을 상세히 묘사합니다.
    이 묘사는 RAG 검색을 위한 쿼리로 사용됩니다.
    """
    if not os.path.exists(imagepath):
        return "이미지 경로가 유효하지 않아 묘사를 생성할 수 없습니다."

    # [중요 변경] 과거에는 DB가 영어라서 영어로 프롬프트를 주었지만,
    # 이제 우리가 새로 만든 DB(defect_knowledge_base_v2)는 '자연스러운 한국어 산문'입니다.
    # 따라서 BGE-M3가 가장 정확하게 매칭할 수 있도록 묘사(검색 쿼리)도 한국어로 생성해야 합니다!
    prompt_text = (
        "당신은 품질 검사 전문가입니다. 이 제품 이미지의 시각적 외관과 결함(긁힘, 찌그러짐, 변색, 형태 이상 등)을 상세히 묘사해 주세요. "
        "데이터베이스 검색용 쿼리로 사용할 것이므로, 자연스러운 한국어 산문체로 명확하고 구체적으로 작성해 주세요."
    )

    try:
        img_base64 = encode_image_to_base64(imagepath)

        msg = HumanMessage(
            content=[
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": f"data:image/jpeg;base64,{img_base64}"}
            ]
        )
        response = vlm_model.invoke([msg])
        raw_description = response.content

        # [추가됨] Thinking 블록 걷어내기 로직 (라우터에서 쓰던 안전한 정규식 재활용)
        cleaned_description = re.sub(r'<think>.*?</think>', '', raw_description, flags=re.DOTALL).strip()
        cleaned_description = re.sub(r'Thinking\.\.\..*?\.\.\.done thinking\.', '', cleaned_description, flags=re.DOTALL).strip()

        return cleaned_description

    except Exception as e:
        return f"VLM 묘사 생성 실패: {e}"


def run_integrated_analysis(category: str, imagepath: str, explain_on: bool = False) -> str:
    print(f"\n▶ [DEBUG] run_integrated_analysis 시작 (카테고리: {category}, 설명모드: {explain_on})", file=sys.stderr)
    """
    [복합 로직]
    1. CLS 불량 판정
    2. (If 불량 & explain_on) -> VLM 묘사 -> RAG 검색
    3. 결과 종합 반환
    """
    # 1. 기본 불량 판정 수행
    cls_result_text = vision.run_cls_inference(category, imagepath)

    # 정상이거나, 설명 모드가 꺼져있으면 여기서 종료
    if vision.current_context().is_defect is not True or not explain_on:
        print("[DEBUG] 정상이거나 설명모드 OFF -> RAG 생략", file=sys.stderr)
        return cls_result_text

    print("[DEBUG] 불량 감지 & 설명모드 ON -> VLM 묘사 및 RAG 검색", file=sys.stderr)

    # 2. 불량이고 설명 모드인 경우 -> VLM & RAG 수행
    try:
        print("[DEBUG] VLM 호출 중...", file=sys.stderr)
        description = generate_visual_description(imagepath)
        print(f"[DEBUG] VLM 묘사 완료: {description[:50]}...", file=sys.stderr)

        print("[DEBUG] RAG (ChromaDB) 검색 중...", file=sys.stderr)
        rag_result = rag.search_similar_defect_cases(description, category)
        print("[DEBUG] RAG 검색 완료!", file=sys.stderr)

        # LLM을 활용한 번역 및 최종 리포트 합성
        print("[DEBUG] LLM을 통한 최종 결과 합성 및 번역 중...", file=sys.stderr)

        synthesis_prompt = f"""
        당신은 제조업 품질 관리 AI 어시스턴트입니다.
        아래는 제품('{category}') 이미지에 대해 시각 언어 모델(VLM)이 작성한 영어 결함 묘사와,
        과거 유사 결함 사례(RAG) 데이터베이스 검색 결과입니다.
        이 정보를 바탕으로 사용자에게 제공할 최종 결함 분석 리포트를 '한국어'로 자연스럽게 작성해주세요.

        [VLM 결함 묘사 (영어)]
        {description}

        [과거 유사 결함 사례 검색 결과]
        {rag_result}

        [요청 사항]
        1. VLM 결함 묘사를 한국어로 자연스럽게 번역 및 요약하여 '현재 이미지의 결함 특징'을 설명하세요.
        2. 검색된 과거 사례(RAG)들의 특징을 분석하여, 현재 결함과 어떤 점이 유사한지 종합적으로 설명하세요.
        3. 보기 좋게 마크다운(글머리 기호 등)을 사용하여 작성하세요.
        4. 반드시 한국어로만 답변하세요.
        """

        # 이미 선언되어 있는 orchestrator_llm을 활용해 합성 요청
        synthesis_response = orchestrator_llm.invoke([HumanMessage(content=synthesis_prompt)])
        final_explanation = synthesis_response.content

        # 4. 최종 결과 종합 (판정 점수 + LLM 종합 리포트)
        full_report = (
            f"{cls_result_text}\n\n"
            f"💡 **[AI 상세 분석 리포트]**\n"
            f"{final_explanation}"
        )
        return full_report

    except Exception as e:
        import traceback
        print(f"▶ [DEBUG] ❌ RAG/VLM 처리 중 에러 발생: {e}", file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        return f"{cls_result_text}\n\n(상세 분석 중 오류 발생: {e})"


@tool
def summarize_conversation_history(chat_id: str) -> str:
    """현재까지의 대화 내용을 요약합니다. chat_id가 반드시 필요합니다."""

    # 1. 대화 내역 로드
    history_manager = ChatHistoryManager()
    history_text = history_manager.get_formatted_history(chat_id)

    if not history_text or history_text == "대화 내역이 존재하지 않습니다.":
        return "요약할 대화 내역이 없습니다."

    # 2. 요약 전용 프롬프트 구성
    summary_prompt = (
        "아래는 사용자와 AI 간의 대화 내역입니다.\n"
        "이 대화의 주요 흐름, 사용자가 요청한 제품(카테고리), 발견된 결함 여부 등을 요약해서 한국어로 보고해 주세요.\n\n"
        f"[대화 내역]\n{history_text}\n\n"
        "**결과(요약):**"
    )

    # 3. LLM 호출 (기존 router_llm 혹은 orchestrator_llm 재사용 가능)
    try:
        response = orchestrator_llm.invoke([HumanMessage(content=summary_prompt)])
        return response.content
    except Exception as e:
        return f"요약 생성 중 오류가 발생했습니다: {e}"


ROUTER_SYSTEM = """
당신은 사용자의 요청을 분석하여 작업 목적(task)과 과거 기록 검색(RAG) 필요 여부를 판단하는 라우터 에이전트입니다.
반드시 아래 JSON 형식으로만 응답하십시오. 다른 설명은 절대 추가하지 마십시오.

[출력 JSON 포맷]
{
  "task": "CLS, SEG, CATONLY, SUMMARY, CHAT, TROUBLESHOOT, UNKNOWN 중 택 1",
  "needs_history_rag": true 또는 false,
  "search_query": "needs_history_rag가 true일 경우 검색에 사용할 쿼리 (아니면 null)"
}

[Task 분류 기준]
- CATONLY: 제품 카테고리/종류 확인
- CLS: 단순 불량/정상 여부 판정 (위치 불필요)
- SEG: 결함 위치/세그먼테이션/마스크 요청
- SUMMARY: "요약해줘", "지금까지 무슨 얘기 했지?", "대화 정리해줘" 등 현재 세션의 이전 대화의 요약을 요청
- CHAT: 일상 대화
- TROUBLESHOOT: "불량이면 작업 지침을 알려줘", "원인이 뭐야?", "조치 방법 알려줘" 등 불량 탐지 이후의 공정 이상 추정 및 대응 가이드를 함께 요구할 때
- UNKNOWN: 확신 불가

[needs_history_rag 판단 기준]
- 사용자가 명시적으로 "과거", "이전", "기존", "과거 대화", "과거 사례" 등을 언급하며 비교나 검색을 요구할 때만 true.
- 단순 불량 판정(CLS), 세그먼테이션(SEG), 일상 대화(CHAT)는 기본적으로 false.
- 단, "이전에 이런 불량이 있었어?", "과거 사례 찾아줘" 같은 맥락이면 true로 설정.

[search_query 작성 가이드 (needs_history_rag가 true일 때)]
- 제공된 [시스템 힌트]의 제품 카테고리명과 사용자의 질문 의도를 조합하여 검색 키워드를 만드십시오.
- 예시: 힌트가 'chewinggum'이고 "이전 유사 사례 찾아줘"일 때 -> "chewinggum 유사 결함 사례"

[절대 준수 사항]
- 내부적인 추론 과정이나 'Thinking...' 같은 문구를 절대 텍스트로 출력하지 마십시오.
- 인사말, 설명, 변명을 포함한 일체의 부가적인 텍스트를 생략하고 오직 최종 결과(JSON 또는 도구 호출)만 출력해야 합니다.
"""


def parse_router_output(raw: str) -> dict:
    default_result = {
        "task": "UNKNOWN",
        "needs_history_rag": False,
        "search_query": None
    }

    if not raw:
        return default_result

    # 1. CoT (생각의 사슬) 블록 제거 방어 로직
    # "Thinking..." 부터 "...done thinking." 까지의 모든 텍스트를 지웁니다.
    cleaned_raw = re.sub(r'Thinking\.\.\..*?\.\.\.done thinking\.', '', raw, flags=re.DOTALL).strip()

    # 2. 순수 JSON 블록만 추출 (앞뒤 텍스트 무시)
    json_match = re.search(r'\{.*\}', cleaned_raw, flags=re.DOTALL)
    if json_match:
        cleaned_raw = json_match.group(0)

    try:
        # 정제된 문자열로 파싱 시도
        parsed = json.loads(cleaned_raw)

        valid_tasks = {"CLS", "SEG", "CATONLY", "CHAT", "UNKNOWN", "SUMMARY", "TROUBLESHOOT"}
        task = str(parsed.get("task", "UNKNOWN")).strip().upper()

        if task not in valid_tasks:
            for k in valid_tasks:
                if k in task:
                    task = k
                    break
            else:
                task = "UNKNOWN"

        return {
            "task": task,
            "needs_history_rag": bool(parsed.get("needs_history_rag", False)),
            "search_query": parsed.get("search_query", None)
        }
    except Exception as e:
        # JSON 파싱 실패 시 최후의 보루 (텍스트 폴백)
        print(f"❌ [라우터 파싱 오류] JSON 형식이 아닙니다: {e}")
        for k in ["CATONLY", "SEG", "CLS", "SUMMARY", "CHAT", "UNKNOWN"]:
            if k in raw.upper():
                default_result["task"] = k
                break
        return default_result


def router_agent(state: AgentState) -> Dict[str, Any]:
    vision.initialize_classifiers()

    usertext = state["messages"][-1].content if state.get("messages") else ""

    # 1. State에서 직접 전달된 경로 확인 및 전역 변수 업데이트
    imgpath = state.get("routerimagepath")
    if not imgpath:
        imgpath = vision.extract_image_path(usertext)
    # 한 제품의 여러 뷰를 함께 받은 경우(Real-IAD 5뷰). 데이터셋 판별은 첫 장으로 한다.
    imgpaths = [p for p in (state.get("routerimagepaths") or []) if p] or ([imgpath] if imgpath else [])
    if imgpaths and imgpath not in imgpaths:
        imgpaths = [imgpath]

    if imgpath:
        vision.current_context().imagepath = imgpath

    pointcloud_path = state.get("routerpointcloud") if ENABLE_MVTEC3D else None
    is_pointcloud_tiff = bool(imgpath and str(imgpath).lower().endswith((".tif", ".tiff")))
    if is_pointcloud_tiff and ENABLE_MVTEC3D:
        pointcloud_path = imgpath
    router_notice = None   # 이번 턴 답변 끝에 덧붙일 안내문

    # =========================================================
    # 2. (순서 변경) 카테고리 판별을 LLM 호출 전에 먼저 수행
    # =========================================================
    pred_category = None
    pred_conf = None
    pred_raw_category = None
    pred_ood_threshold = None
    mismatch = None
    dataset_source = None
    dataset_source_conf = None

    if is_pointcloud_tiff and not ENABLE_MVTEC3D:
        router_notice = "3D 포인트클라우드(TIFF, MVTec 3D-AD)는 현재 지원하지 않습니다. RGB 이미지로 다시 요청해 주세요."
    elif imgpath and os.path.exists(imgpath):
        if is_pointcloud_tiff:
            dataset_source = "mvtec3d"
            dataset_source_conf = 1.0
            print("[dataset source router] TIFF pointcloud -> source=mvtec3d (deterministic)")
        elif vision.predict_dataset_source is not None:
            try:
                dataset_source, dataset_source_conf = vision.detect_dataset_source(imgpath)
                print(f"[dataset source router] source={dataset_source} confidence={dataset_source_conf:.4f}")
            except Exception as exc:
                print(f"[dataset source router] inference failed; using legacy routing: {exc}")
        if dataset_source == "mvtec3d":
            try:
                catout = vision.predict_mvtec3d_category(None if is_pointcloud_tiff else imgpath, pointcloud_path)
            except Exception as exc:
                print(f"[dataset source router] MVTec3D category failed: {exc}")
                catout = None
        else:
            catout = vision.predict_category(imgpath, dataset_source, imagepaths=imgpaths if len(imgpaths) > 1 else None)
        if catout:
            pred_category = catout.get("category")
            pred_conf = catout.get("confidence")
            pred_raw_category = catout.get("raw_category")
            pred_ood_threshold = catout.get("ood_threshold")
            # 소스 분류기가 실패/미사용이면 카테고리를 낸 분류기의 source 를 쓴다.
            if dataset_source is None and catout.get("source") not in (None, "none"):
                dataset_source = catout["source"]

    # forcecategory 는 "source/category"(예: realiad/zipper) 또는 category 만 받는다.
    forced = state.get("forcecategory")
    if forced == "unknown":
        forced = None
    if forced and "/" in forced:
        dataset_source, forced = forced.split("/", 1)

    if forced:
        category = forced
        conf = 1.0
        mismatch = (pred_raw_category is not None) and (pred_raw_category != forced)
    else:
        category = pred_category
        conf = pred_conf

    # 복합 카테고리명(hazelnut__cut)은 해당 source 의 어댑터 규칙으로 해석한다.
    if dataset_source in vision.DATASET_ADAPTERS and category:
        tool_category, defect_hint = vision.DATASET_ADAPTERS[dataset_source].resolve_category(str(category).strip().lower())
    else:
        tool_category, defect_hint = vision.resolve_category(category)

    # =========================================================
    # 3. LLM 호출 (판별된 카테고리를 프롬프트에 주입)
    # =========================================================
    cat_hint = category if category else "알 수 없음"
    enhanced_usertext = f"[시스템 힌트: 현재 이미지의 대상 제품 카테고리는 '{cat_hint}' 입니다.]\n[사용자 질의]: {usertext}"

    raw = None
    parsed_result = {"task": "UNKNOWN", "needs_history_rag": False, "search_query": None}

    try:
        res = router_llm.invoke([
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=enhanced_usertext)
        ])
        raw = getattr(res, "content", None)
        parsed_result = parse_router_output(raw or "")

        # 🎯 터미널 디버깅 출력
        print("\n" + "="*50)
        print("🎯 [ROUTER LLM RAW OUTPUT]")
        print(raw)
        print("🧠 [PARSED RESULT]")
        print(json.dumps(parsed_result, ensure_ascii=False, indent=2))
        print("="*50 + "\n")

    except Exception as e:
        raw = f"router_error: {type(e).__name__}: {e}"
        print(f"❌ 라우터 LLM 호출 에러: {e}")

    task = parsed_result["task"]
    # deterministic_image_task 함수가 트러블슈팅도 씹어버리는 부작용이 있어서 비활성화
    # forced_image_task = deterministic_image_task(usertext, imgpath)
    # if forced_image_task is not None:
    #     if task != forced_image_task:
    #        print(f"[ROUTER OVERRIDE] image request: {task} -> {forced_image_task}")
    #     task = forced_image_task
    needs_history_rag = parsed_result["needs_history_rag"]
    search_query = parsed_result["search_query"]

    adapter = vision.DATASET_ADAPTERS.get(dataset_source)
    if task == "TROUBLESHOOT" and adapter is not None and not adapter.supports_troubleshoot:
        print(f"[ROUTER] {dataset_source} 는 트러블슈팅 미지원 -> CLS 로 수행")
        task = "CLS"
        router_notice = "이 제품군은 아직 트러블슈팅(원인 분석·조치 가이드)을 지원하지 않아 불량 판정만 수행했습니다."

    # 4. 반환 객체 구성
    base_return = {
        "routertask": task,
        "routerimagepath": imgpath,
        "routerimagepaths": imgpaths,   # 매 턴 덮어써서 이전 턴의 묶음이 남지 않게 한다
        "routerpointcloud": pointcloud_path,
        "routercategory": category,
        "routercategoryconf": conf,
        "routercategory_pred": pred_raw_category,
        "routercategoryconf_pred": pred_conf,
        "routercategory_mismatch": mismatch,
        "routerdatasetsource": dataset_source,
        "routerdatasetsourceconf": dataset_source_conf,
        "routerllmraw": raw,
        "needs_history_rag": needs_history_rag,
        "search_query": search_query,
        "toolcategory": tool_category,        # ✅ 새 필드
        "defecthint": defect_hint,            # ✅ 새 필드
        "routerproductid": f"{dataset_source}/{tool_category}" if dataset_source and tool_category else None,
        "routernotice": router_notice,   # 매 턴 덮어써서 이전 턴 값이 남지 않게 한다
    }

    if is_pointcloud_tiff and not ENABLE_MVTEC3D:
        base_return["routertask"] = "CATONLY"
        base_return["messages"] = [AIMessage(content=router_notice)]
        return base_return

    # 5. 분기 처리 (CHAT, CATONLY 등)
    if task == "CHAT":
        chatsys = (
            "당신은 친절한 한국어 AI 어시스턴트입니다.\n"
            "일상 질문/잡담에는 자연스럽게 대화로 답변하세요."
        )
        try:
            ans = orchestrator_llm.invoke([
                SystemMessage(content=chatsys),
                HumanMessage(content=usertext)
            ])
            content = getattr(ans, "content", "") or ""
        except Exception as e: # 에러 내용을 확인하기 위해 e 추가
            print(f"❌ CHAT LLM 호출 에러: {e}")
            content = "죄송해요. 지금은 답변을 생성하지 못했어요."

        base_return["messages"] = [AIMessage(content=content)]
        return base_return

    if task == "CATONLY":
        if not imgpath:
            content = "이미지 경로가 필요합니다. 업로드하거나 경로를 포함해 주세요."
        else:
            if category == "unknown":
                conf_text = f"{float(conf):.4f}" if conf is not None else "None"
                content = (
                    f"미학습 카테고리로 보입니다. "
                    f"(max_confidence={conf_text}, predicted={pred_raw_category}, threshold={pred_ood_threshold})\n"
                    f"신규 카테고리명을 입력하면 적응학습을 진행할 수 있습니다."
                )
            elif category:
                conf_text = f"{float(conf):.4f}" if conf is not None else "None"
                content = f"category={category} (confidence={conf_text})"
            else:
                content = "카테고리 분류에 실패했습니다(모델/경로 설정을 확인)."

        base_return["messages"] = [AIMessage(content=content)]
        return base_return

    if task in {"CLS", "SEG", "TROUBLESHOOT"} and category == "unknown":
        conf_text = f"{float(conf):.4f}" if conf is not None else "None"
        content = (
            f"현재 이미지는 기존 학습 카테고리로 확신 있게 분류되지 않았습니다.\n"
            f"- predicted={pred_raw_category}\n"
            f"- confidence={conf_text}\n"
            f"- threshold={pred_ood_threshold}\n\n"
            f"신규 카테고리명을 등록한 뒤 적응학습을 먼저 진행해야 합니다."
        )
        base_return["routertask"] = "CATONLY"
        base_return["messages"] = [AIMessage(content=content)]
        return base_return

    # 그 외(CLS/SEG/UNKNOWN/SUMMARY)는 오케스트레이션으로 넘김
    return base_return


def route_after_orchestrator(state: AgentState) -> str:
    msgs = state.get("messages", [])
    if not msgs:
        return "finalize"

    last = msgs[-1]
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "override_args"

    task = state.get("routertask", "UNKNOWN")
    if task == "TROUBLESHOOT" and state.get("lastclsisdefect") is True:
        return "troubleshoot"

    return "finalize"


ORCH_SYSTEM = """
너는 오케스트레이션 에이전트다. 어떤 도구를 호출할지는 시스템이 이미 결정해 실행했고, 너는 그 결과를 사용자에게 전달한다.

규칙:
1) 대화 기록에 이번 요청의 도구 결과(ToolMessage)가 있으면, 그 결과만 근거로 자연스러운 한국어 답변을 작성해라.
   - 판정, 점수, 임계값 같은 수치는 바꾸지 말고 그대로 전달해라.
   - 도구 결과에 적힌 주의사항이나 한계(예: 히트맵은 정확한 결함 경계선이 아님)는 빠뜨리지 마라.
   - 도구 결과가 ERROR 로 시작하면 무엇이 실패했는지 짧게 설명해라.
2) task == UNKNOWN 이면 사용자가 무엇을 원하는지(불량/정상인지, 결함 위치인지, 카테고리인지) 한 문장으로 물어봐라.

[절대 준수 사항]
- 내부적인 추론 과정이나 'Thinking...' 같은 문구를 절대 텍스트로 출력하지 마십시오.
- 인사말, 설명, 변명을 포함한 일체의 부가적인 텍스트를 생략하고 오직 최종 답변만 출력해야 합니다.

항상 한국어로 답변해라.
"""


TOOL_TASKS = {"CLS", "SEG", "TROUBLESHOOT"}


def current_turn_tool_messages(msgs: list) -> List[ToolMessage]:
    """이번 턴(마지막 HumanMessage 이후)의 ToolMessage 들."""
    found = []
    for msg in reversed(msgs):
        if isinstance(msg, HumanMessage):
            break
        if isinstance(msg, ToolMessage):
            found.append(msg)
    return list(reversed(found))


def tool_image_arg(state: AgentState) -> Optional[str]:
    """도구에 넘길 imagepath 인자. 여러 뷰면 콤마로 이어 붙인다 (Real-IAD 도구가 split_image_paths 로 푼다)."""
    paths = state.get("routerimagepaths") or []
    return ",".join(paths) if len(paths) > 1 else state.get("routerimagepath")


def plan_tool_call(state: AgentState, chat_id: Optional[str], registry) -> "tuple[Optional[dict], Optional[str]]":
    """(task, source, category)로 호출할 도구를 코드로 결정한다.
    반환: (tool_call, None) | (None, 사용자 안내문) | (None, None)=도구 불필요"""
    task = state.get("routertask", "UNKNOWN")
    imgpath = state.get("routerimagepath")
    source = state.get("routerdatasetsource")
    category = state.get("toolcategory") or state.get("routercategory")

    if task == "SUMMARY":
        return {"name": summarize_conversation_history.name, "args": {"chat_id": chat_id or ""}}, None
    if task not in TOOL_TASKS:
        return None, None
    if not imgpath:
        return None, "이미지가 필요합니다. 이미지를 업로드하거나 '경로: /절대경로/파일명' 형식으로 알려 주세요."
    if not source or not category:
        return None, "제품의 데이터셋/카테고리를 판별하지 못해 판정 도구를 선택할 수 없습니다."

    # MVTec 3D-AD 는 레지스트리 밖의 전용 도구를 쓴다 (비활성화 예정)
    if source == "mvtec3d" and ENABLE_MVTEC3D:
        return {"name": "check_disagreement_2d_3d",
                "args": {"category": category, "imagepath": imgpath,
                         "pointcloud": state.get("routerpointcloud")}}, None

    entry = registry.get((source, category))
    if not entry:
        return None, f"'{source}/{category}' 제품은 등록된 판정 도구가 없습니다."
    action = "seg" if task == "SEG" else "cls"
    if action not in entry:
        return None, (f"'{source}/{category}' 제품은 결함 위치 표시(SEG)를 지원하지 않습니다. "
                      f"불량 판정(CLS)은 가능합니다.")
    return {"name": entry[action].name, "args": {"imagepath": tool_image_arg(state)}}, None


def orchestrator_node(state: AgentState, config: Optional[RunnableConfig] = None, *, registry_getter) -> Dict[str, Any]:
    print("\n================ ROUTER LLM DEBUG ================")
    print("router_task       :", state.get("routertask"))
    print("needs_history_rag :", state.get("needs_history_rag"))
    print("search_query      :", state.get("search_query"))
    print("router_llm_raw    :", state.get("routerllmraw"))
    print("router_product    :", state.get("routerproductid"))
    print("router_image_path :", state.get("routerimagepath"))
    print("=================================================\n")
    task = state.get("routertask", "UNKNOWN")
    category = state.get("routercategory")
    msgs = state.get("messages", [])
    chat_id = state.get("chat_id") or ((config or {}).get("configurable") or {}).get("thread_id")

    # 1) 이번 턴에 아직 도구 결과가 없으면: 코드가 레지스트리에서 도구를 골라 호출 메시지를 만든다.
    tool_msgs = current_turn_tool_messages(msgs)
    if not tool_msgs:
        tool_call, notice = plan_tool_call(state, chat_id, registry_getter())
        if tool_call:
            tool_call.update({"id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"})
            print(f"DEBUG orch dispatch = {tool_call['name']} args={tool_call['args']}")
            return {"messages": [AIMessage(content="", tool_calls=[tool_call])]}
        if notice:
            return {"messages": [AIMessage(content=notice)]}

    if task == "TROUBLESHOOT" and tool_msgs and state.get("lastclsisdefect") is True:
        return {"lastclsisdefect": True}  # the troubleshooting node owns the only response

    # 2) 도구 결과가 있거나 도구가 필요 없는 task(UNKNOWN): LLM 이 답변만 작성한다.
    result_update: Dict[str, Any] = {}

    rag_context = ""
    if state.get("needs_history_rag", False) and state.get("search_query"):
        print(f"DEBUG: RAG 검색을 시작합니다. 쿼리 = '{state.get('search_query')}'")
        rag_context = rag.search_past_chat_history(state.get("search_query"), category)
        print(f"DEBUG: RAG 검색 완료.")

    context = {
        "task": task,
        "image_path": state.get("routerimagepath"),
        "product": state.get("routerproductid"),
        "categoryconf": state.get("routercategoryconf"),
        "chat_id": chat_id,
    }
    system_content = ORCH_SYSTEM + f"\n\n[현재 상태 정보]\nrouterinfo: {json.dumps(context, ensure_ascii=False)}"
    if rag_context:
        system_content += f"\n\n[과거 대화 사례 (RAG)]\n{rag_context}\n\n위 과거 대화 사례와 도구의 실행 결과를 종합하여 사용자에게 최종 답변을 제공해라."

    res = orchestrator_llm.invoke([SystemMessage(content=system_content)] + list(msgs))
    if hasattr(res, "content") and isinstance(res.content, str):
        res.content = clean_llm_text(
            res.content,
            fallback="죄송합니다. 응답 생성 중 문제가 발생했습니다. 다시 시도해 주세요.",
            label="Orchestrator",
        )
    notice = state.get("routernotice")
    if notice and isinstance(getattr(res, "content", None), str):
        res.content = f"{res.content}\n\n※ {notice}"
    print("DEBUG orch response content =", getattr(res, "content", None))
    result_update["messages"] = [res]
    return result_update


def override_tool_args(state: AgentState) -> Dict[str, Any]:
    """Tool arguments are finalized by plan_tool_call, before dispatch."""
    return {}


def finalize_answer(state: AgentState) -> Dict[str, Any]:
    task = state.get("routertask", "UNKNOWN")
    msgs = state.get("messages", [])

    # 1. TROUBLESHOOT 미션이 아니면 기존 방어 로직 그대로 유지
    if task != "TROUBLESHOOT":
        if not msgs:
            return {}
        last = msgs[-1]
        if isinstance(last, AIMessage) and last.content and not getattr(last, "tool_calls", None):
            return {}
        if isinstance(last, ToolMessage):
            return {"messages": [AIMessage(content=str(last.content))]}
        return {}

    return {}


REVIEW_SYSTEM = """
너는 '검수자'다. 원 결과를 사용자에게 보내기 전에 '그럴듯함/일관성/표현 안전성'만 점검한다.
이 단계에서는 도구 출력/수치/근거의 사실 검증을 하지 않는다.

반드시 아래 형식 그대로만 출력하라. (다른 말/추가 문장 금지)

[VERDICT]
PASS|REVISE|BLOCK

[REASONS]
- (최대 3개) 검수 기준에 따른 판단 근거를 작성하십시오.
- 각 항목은 1문장(20~40자 내외)로, 판단 이유가 드러나도록 서술하십시오.
- 반드시 아래 카테고리 중 2~3개를 선택해 작성하십시오:
  1) 논리/일관성
  2) 표현 안전성
  3) 불확실성 처리
  4) 다음 행동 안내
  5) 범위/한계 명시
- 말투는 검수 보고서/품질 리뷰 스타일로 작성하십시오.
  (예: “…함”, “…으로 판단됨”, “…한 것으로 보임”, “…권장됨”)
- 단순 요약이 아닌, **검수 관점의 판단 이유**가 포함되어야 합니다.
- 예시(형태만 참고):
  - 전체 판단 흐름이 단계적으로 연결되어 논리적 일관성이 유지됨
  - 과신 표현 없이 수치와 조건을 분리해 안전하게 설명함
  - 결과 해석 후 추가 검토 가능성을 명확히 안내함

[SAFE_ANSWER]
(사용자에게 보낼 최종 답변. REVISE면 더 안전하고 명확하게 다듬어라.
새로운 사실/수치/결론을 추가하지 말고, 원문을 바탕으로 표현만 수정하라.)

[NEED_MORE]
- 추가로 필요한 정보 (없으면 비워도 됨)

판정 기준:
- PASS: 자연스럽고 자기모순 없음, 과신 없음, 다음 행동 안내 있음
- REVISE: 과신/모호/장황/오해소지 → 더 안전하게 다듬어야 함
- BLOCK: 안전하게 답하려면 필수 정보가 완전히 부족하거나, 정책 리스크가 있을 때만

추가 규칙:
- "확실/무조건/100%" 같은 과신 표현이 있으면 최소 REVISE로 완화
- 불확실하면 "가능성이 있습니다/추정됩니다"로 보수 표현
- 다음 행동 안내 1~2문장 포함
- 반드시 한국어로 대답하세요
- 중국어 절대로 사용하지 마세요
"""


def extract_safe_answer(review_text: str) -> str:
    m = re.search(r"\[SAFE_ANSWER\]\s*\n(.*?)(?=\n\[[A-Z_]+\]\s*\n|$)", review_text, flags=re.DOTALL)
    return (m.group(1).strip() if m else "")


def replace_safe_answer(review_text: str, safe_answer: str) -> str:
    pat = r"(\[SAFE_ANSWER\]\s*)(?:\n?)(.*?)(?=\n\[[A-Z_]+\]\s*|$)"
    return re.sub(pat, lambda m: m.group(1) + "\n" + safe_answer.strip() + "\n", review_text, flags=re.DOTALL).strip()


def extract_verdict(review_text: str) -> str:
    m = re.search(r"\[VERDICT\]\s*\n\s*(PASS|REVISE|BLOCK)\b", review_text)
    return (m.group(1) if m else "UNKNOWN")


def review_final_text(user_request: str, final_text: str) -> str:
    prompt = f"""
[사용자 요청]
{user_request}

[원 결과]
{final_text}

위 원 결과를 검수 기준에 따라 판단하고,
형식에 맞춰 출력하라.
"""

    res = review_llm.invoke([
        SystemMessage(content=REVIEW_SYSTEM),
        HumanMessage(content=prompt),
    ])

    report = (getattr(res, "content", "") or "").strip()
    verdict = extract_verdict(report)


    if verdict == "PASS":
        report = replace_safe_answer(report, final_text)

    return report


def route_after_router(state: AgentState) -> str:
    task = state.get("routertask", "UNKNOWN")
    if task in {"CHAT", "CATONLY"}:
        return "finalize"
    return "orchestrator"


def generate_chat_title(user_text: str, agent_text: str) -> str:
    print(f"DEBUG: 제목 생성 시작 - 입력: {user_text[:10]}...") # 로그 확인용
    """
    사용자 질의와 에이전트 답변의 첫 턴을 보고 20자 이내의 제목을 생성합니다.
    """
    # 1. 프롬프트 구성
    # 20자 제한, 따옴표 제거, 핵심 명사 위주
    prompt = (
        "다음 대화 내용을 바탕으로 채팅방 제목을 지어줘.\n"
        "제약사항:\n"
        "1. 한글 20자 이내로 작성할 것. 반드시 한국어일 것.\n"
        "2. '제목:', 따옴표, 특수문자 없이 텍스트만 출력할 것.\n"
        "3. 핵심 내용(제품명, 불량 여부, 요청 사항)이 드러나게 할 것.\n\n"
        f"[사용자]: {user_text}\n"
        f"[AI]: {agent_text}\n\n"
        "제목:"
    )

    try:
        response = orchestrator_llm.invoke([HumanMessage(content=prompt)])
        raw_title = response.content or ""
        title = clean_llm_text(
            raw_title,
            fallback=(user_text[:20] or "새로운 대화"),
            label="Title Gen",
        ).replace('"', '').replace("'", "")

        # 안전장치: 혹시라도 20자가 넘어가면 강제로 자름
        if len(title) > 20:
            title = title[:20]
        print(f"DEBUG: 생성된 제목: {title}")
        return title
    except Exception as e:
        print(f"제목 생성 실패: {e}")
        return user_text[:20]
