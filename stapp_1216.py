"""Streamlit 진입점. 실행 요청·세션 관리·화면 순서만 담당합니다."""
from __future__ import annotations

import os
import re
import time
import uuid
import hashlib
from datetime import datetime
from typing import Any, Dict
import streamlit as st

import new_agent_1216 as agent
from chat_0327 import ChatHistoryManager

from config import (
    ENABLE_MVTEC3D,
    INTRO,
    MIN_ADAPTIVE_SAMPLES,
    RECENT_LOG_PATH,
    UPLOADDIR,
    ensure_directories,
)
import ui_components as ui
import adaptive
import reports
st.set_page_config(page_title="VISA + DS-MVTec Adaptive Learning", layout="wide")

# --- UI tuning: bigger chat font / input font ---
st.markdown(
    """
    <style>
      /* chat message text */
      .stChatMessage p, .stChatMessage div, .stChatMessage span { font-size: 18px !important; line-height: 1.55; }
      /* chat input */
      .stChatInput textarea { font-size: 18px !important; line-height: 1.45; }
      /* markdown in main area (optional) */
      .main p { font-size: 17px; }
    </style>
    """,
    unsafe_allow_html=True,
)

ensure_directories()
if "history_manager" not in st.session_state:
    st.session_state.history_manager = ChatHistoryManager()

if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = None

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": INTRO, "images": []}]

if "pending_action" not in st.session_state:
    st.session_state.pending_action = None

if "lastimagepath" not in st.session_state:
    st.session_state.lastimagepath = None

if "attached_imagepaths" not in st.session_state:
    st.session_state.attached_imagepaths = []

if "lastoutputtext" not in st.session_state:
    st.session_state.lastoutputtext = None

if "lastmaskpath" not in st.session_state:
    st.session_state.lastmaskpath = None

if "lastimageforoverlay" not in st.session_state:
    st.session_state.lastimageforoverlay = None

if "overlayalpha" not in st.session_state:
    st.session_state.overlayalpha = 0.5

# recent logs (in-memory)
if "recent_logs" not in st.session_state:
    st.session_state.recent_logs = []  # list of dicts

if "lastimagepath" not in st.session_state:
    st.session_state.lastimagepath = None
if "lastmaskpath" not in st.session_state:
    st.session_state.lastmaskpath = None
if "lastsegjson" not in st.session_state:
    st.session_state.lastsegjson = None

if "bootstrapped" not in st.session_state:
    st.session_state.bootstrapped = True
    st.session_state.show_alert = False
    st.session_state.alert_title = ""
    st.session_state.alert_msg = ""
    st.session_state._alert_rerun_once = False

if "review_enabled" not in st.session_state:
    st.session_state.review_enabled = False
if "pending_new_category_name" not in st.session_state:
    st.session_state.pending_new_category_name = ""

if "pending_unknown_imagepath" not in st.session_state:
    st.session_state.pending_unknown_imagepath = None

if "adaptive_train_log" not in st.session_state:
    st.session_state.adaptive_train_log = ""
if "adaptive_training_running" not in st.session_state:
    st.session_state.adaptive_training_running = False

if "adaptive_training_status" not in st.session_state:
    st.session_state.adaptive_training_status = ""

if "adaptive_training_target" not in st.session_state:
    st.session_state.adaptive_training_target = ""

# --- [신규 추가] 트러블슈팅 및 우측 패널 제어용 상태 ---
if "is_troubleshooting_running" not in st.session_state:
    st.session_state.is_troubleshooting_running = False

if "expert_log" not in st.session_state:
    st.session_state.expert_log = []  # 실시간 분석 메시지 누적용 list

# 에이전트별 개별 최종 서머리 저장 공간
if "trouble_quality" not in st.session_state: st.session_state.trouble_quality = ""
if "trouble_cause" not in st.session_state: st.session_state.trouble_cause = ""
if "trouble_history" not in st.session_state: st.session_state.trouble_history = ""
if "trouble_guide" not in st.session_state: st.session_state.trouble_guide = ""

# 각 에이전트가 참고한 RAG 원본 문서 저장 공간
if "rag_quality_doc" not in st.session_state: st.session_state.rag_quality_doc = ""
if "rag_cause_doc" not in st.session_state: st.session_state.rag_cause_doc = ""
if "rag_history_doc" not in st.session_state: st.session_state.rag_history_doc = ""
if "rag_guide_doc" not in st.session_state: st.session_state.rag_guide_doc = ""
def append_recent_log(entry: Dict[str, Any], keep: int = 50) -> None:
    """
    최근 로그 저장(세션 + 디스크 jsonl).
    """
    entry = dict(entry)

    # ✅ 업로드 전에 로그가 찍히는 예외 방지: 세션 없으면 하나 발급
    if not st.session_state.get("report_session_id"):
        _new_report_session()

    # ✅ 보고서 기준 필드(무조건 들어가게)
    entry["session_id"] = st.session_state.report_session_id
    entry["ts"] = entry.get("ts") or datetime.now().isoformat(timespec="seconds")
    entry["imagepath"] = entry.get("imagepath") or st.session_state.get("lastimagepath")
    st.session_state.recent_logs.append(entry)
    if len(st.session_state.recent_logs) > keep:
        st.session_state.recent_logs = st.session_state.recent_logs[-keep:]

    # disk append
    try:
        reports.append_log(entry)
    except Exception:
        pass


def _new_report_session():
    sid = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    st.session_state.report_session_id = sid
    # 세션별 저장 폴더(권장)
    session_dir = os.path.join(UPLOADDIR, sid)
    os.makedirs(session_dir, exist_ok=True)
    st.session_state.report_session_dir = session_dir

    # 세션이 바뀌면 결과물/캐시도 같이 초기화(원하는 것만)
    st.session_state.lastmaskpath = None
    st.session_state.lastsegjson = None


def save_uploaded_file(uploaded_file) -> str:
    # 세션 폴더에 저장
    session_dir = st.session_state.get("report_session_dir", UPLOADDIR)
    safe_name = uploaded_file.name.replace("/", "_").replace("\\", "_")
    save_path = os.path.join(session_dir, safe_name)
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getvalue())
    print("SAVE_PATH:", save_path)
    print("SAVE_EXISTS:", os.path.exists(save_path))
    return save_path


def _ensure_new_session_if_new_upload(uploaded_file) -> None:
    if uploaded_file is None:
        return
    # """
    # 업로드 파일이 '새로운 내용'이면 새 세션 발급.
    # 파일명 말고 파일 내용 hash로 비교.
    # """
    data = uploaded_file.getvalue()
    file_hash = hashlib.md5(data).hexdigest()
    prev_hash = st.session_state.get("last_upload_hash")

    if prev_hash != file_hash:
        st.session_state.last_upload_hash = file_hash
        _new_report_session()


def _safe_rerun():
    """Streamlit rerun API changed across versions."""
    if hasattr(st, "rerun"):
        st.rerun()
    elif hasattr(st, "experimental_rerun"):
        st.experimental_rerun()

def run_adaptive_training(new_category):
    """Render training events; execution and locking belong to the backend."""
    st.session_state.adaptive_training_running = True
    st.session_state.adaptive_training_target = new_category
    st.session_state.adaptive_train_log = ""
    success = False
    logs = []
    status = st.status(f"적응학습: {new_category}", expanded=True)
    progress = st.progress(0)
    log_view = st.empty()
    try:
        for event in agent.stream_adaptive_training(new_category):
            st.session_state.adaptive_training_status = event.message
            logs.append(event.message)
            logs = logs[-80:]
            log_view.code("\n".join(logs[-25:]), language="text")
            if event.total:
                progress.progress(min(1.0, event.current / max(1, event.total)),
                                  text=f"{event.current}/{event.total} epoch")
            if event.kind == "completed":
                success = event.success is True
                status.update(label=event.message, state="complete" if success else "error", expanded=True)
        if success:
            progress.progress(1.0)
        return success
    except Exception as exc:
        logs.append(f"[ERROR] {exc}")
        st.session_state.adaptive_training_status = "실패"
        status.update(label=f"적응학습 실패: {exc}", state="error", expanded=True)
        return False
    finally:
        st.session_state.adaptive_train_log = "\n".join(logs)[-20000:]
        st.session_state.adaptive_training_running = False


ui._rt_init_state()
mode, pdf_build_clicked = ui.render_toolbar()

if mode == "💬 채팅" and pdf_build_clicked:
    try:
        st.session_state.last_report_pdf = reports.build_summary_pdf_pil(
            st.session_state.get("report_session_id"), RECENT_LOG_PATH)
        st.toast("PDF 생성 완료")
    except Exception as exc:
        st.error(f"PDF 생성 실패: {exc}")

def _rt_step_once():
    if st.session_state.rt_state != ui.RT_STATE["RUNNING"]:
        return
    now = time.time()
    if now - st.session_state.rt_last_ts < float(st.session_state.rt_interval):
        return
    st.session_state.rt_last_ts = now
    if st.session_state.ts_cursor >= len(st.session_state.ts_records):
        st.session_state.rt_state = ui.RT_STATE["IDLE"]
        return
    rec = st.session_state.ts_records[st.session_state.ts_cursor]
    result = agent.inspect_product("visa", "candle", [rec["image_path"]])
    st.session_state.rt_events.append({"time": rec["ts"].strftime("%Y-%m-%d %H:%M:%S"),
        "path": rec["image_path"], "result": result["finaltext"], "defect": result["is_defect"] is True})
    st.session_state.rt_events = st.session_state.rt_events[-30:]
    st.session_state.ts_cursor += 1
    if result.get("error"):
        st.error(result["error"])
        st.session_state.rt_state = ui.RT_STATE["STOPPED"]
    elif result["is_defect"] is True:
        st.session_state.rt_state = ui.RT_STATE["ALERT"]

if mode == "🚨 실시간 이상탐지":
    ui.render_realtime_view(_rt_step_once, _safe_rerun)

# WinCLIP 적응형 검사 (winclip_adapt/): 채팅 페이지에서 실행, 결과는 오른쪽 패널.
# 모델은 처음 적응형 검사를 요청할 때 불러온다 (wc_chat_bridge.engine).
import sys
_wc_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "winclip_adapt")
if _wc_dir not in sys.path:
    sys.path.append(_wc_dir)
import wc_chat_bridge as wc_bridge


def _ensure_chat(title: str):
    if not st.session_state.get("current_chat_id"):
        new_chat = st.session_state.history_manager.create_new_chat(title=(title[:20] or "새로운 대화"))
        st.session_state.history_manager.save_chat(new_chat)
        st.session_state.current_chat_id = new_chat["id"]
        st.session_state.pending_select_id = new_chat["id"]


def _post(role: str, text: str, images=None, attachments=None):
    """채팅 화면과 대화 기록에 한 줄 추가 (적응형 검사용)."""
    st.session_state.messages.append({"role": role, "content": text, "images": images or []})
    content = text if role == "user" else {"finaltext": text, "maskpath": None, "overlaypath": None, "segjson": None}
    st.session_state.history_manager.append_message(chat_id=st.session_state.current_chat_id,
                                                    role="user" if role == "user" else "agent",
                                                    content=content, attachments=attachments)

ui.render_sidebar()
act = st.session_state.pop("pending_action", None)
print("PENDING_ACTION:", act)
if act:
    kind, payload = act

    def _clear_chat_runtime_state():
        st.session_state.attached_imagepaths = []
        st.session_state.lastimagepath = None
        st.session_state.lastoutputtext = None
        st.session_state.lastmaskpath = None
        st.session_state.lastsegjson = None
        st.session_state.lastimageforoverlay = None
        st.session_state.pending_unknown_imagepath = None
        st.session_state.pending_new_category_name = ""
        st.session_state.adaptive_train_log = ""
        st.session_state.pending_agent = None
        st.session_state.running_outside = False
        st.session_state.lastimagegroup = []
        st.session_state.lastrgbpath = None
        st.session_state.last3dpath = None
        st.session_state.last_report_pdf = None
        ui.clear_analysis_panel()

    if kind == "new_chat":
        new_id = payload
        st.session_state.current_chat_id = new_id
        _clear_chat_runtime_state()
        st.session_state.messages = [{"role": "assistant", "content": INTRO, "images": []}]

        # agent 전역 이미지 상태도 같이 초기화
        agent.reset_chat_context(st.session_state.get("current_chat_id"))
    elif kind == "load_chat":
        selected_id = payload
        st.session_state.current_chat_id = selected_id
        _clear_chat_runtime_state()
        print("SELECTED_ID:", selected_id)

        # agent 전역 상태 초기화
        agent.reset_chat_context(st.session_state.get("current_chat_id"))

        saved_chats_dispatch = st.session_state.history_manager.load_all_chats()
        print("ALL_CHAT_IDS:", [c.get("id") for c in saved_chats_dispatch])

        if selected_id is None:
            st.session_state.messages = [
                {"role": "assistant", "content": INTRO, "images": []}
            ]
        else:
            chat_data = next(
                (c for c in saved_chats_dispatch if c.get("id") == selected_id),
                None
            )
            print("CHAT_DATA_FOUND:", chat_data is not None)
            if chat_data:
                print("MESSAGE_COUNT:", len(chat_data.get("messages", [])))
                print("RAW_MESSAGES:", chat_data.get("messages", []))

            restored_msgs = []

            if chat_data and "messages" in chat_data:
                for m in chat_data["messages"]:
                    msg_type = m.get("type", "")
                    role = "user" if msg_type == "user" else "assistant"

                    raw_content = m.get("content", "")

                    # content는 무조건 문자열로 맞춤
                    if isinstance(raw_content, dict):
                        content = raw_content.get("finaltext", str(raw_content))
                    else:
                        content = str(raw_content)

                    msg_obj = {
                        "role": role,
                        "content": content,
                        "images": []
                    }

                    # user 첨부 이미지 복원
                    if role == "user":
                        for path in (m.get("attachments") or []):
                            if path:
                                msg_obj["images"].append({
                                    "path": path,
                                    "caption": "첨부 이미지"
                                })

                    # assistant 쪽도 저장된 maskpath 정도만 단순 복원
                    if role == "assistant" and isinstance(raw_content, dict):
                        for key in ("task", "category", "is_rag_saved", "results", "dynamic_seg_ctx"):
                            if key in raw_content:
                                msg_obj[key] = raw_content[key]
                        msg_obj["images"] = [image for image in raw_content.get("images", [])
                                             if image.get("path") and os.path.exists(image["path"])]
                        mask_path = raw_content.get("maskpath")
                        if mask_path and os.path.exists(mask_path) and not any(image["path"] == mask_path for image in msg_obj["images"]):
                            msg_obj["images"].append({
                                "path": mask_path,
                                "caption": "마스크"
                            })

                    restored_msgs.append(msg_obj)
            for saved in reversed(restored_msgs):
                if saved["role"] == "user" and saved.get("images"):
                    paths = [im["path"] for im in saved["images"]]
                    st.session_state.lastimagepath = paths[-1]
                    st.session_state.lastimagegroup = paths
                    break
            print("RESTORED_MSGS:", restored_msgs)
            st.session_state.messages = restored_msgs or [
                {"role": "assistant", "content": INTRO, "images": []}
            ]
            print("FINAL_SESSION_MESSAGES:", st.session_state.messages)

        st.rerun()

    elif kind == "delete_chat":
        target_id = payload

        ok = st.session_state.history_manager.delete_chat(target_id)

        if ok:
            if target_id == st.session_state.get("current_chat_id"):
                st.session_state.current_chat_id = None
                _clear_chat_runtime_state()
                st.session_state.messages = [{"role": "assistant", "content": INTRO, "images": []}]

                agent.reset_chat_context(st.session_state.get("current_chat_id"))

            st.toast("대화를 삭제했습니다.")
            st.rerun()
        else:
            st.warning("삭제할 대화를 찾지 못했습니다.")

main_col, right_col = st.columns([6.5, 3.5])
ui.render_chat_messages(main_col, agent)
st.session_state.right_panel_placeholder = right_col.empty()
ui.render_right_panel(st.session_state.right_panel_placeholder.container(),
                      lambda: wc_bridge.render_panel(post=_post))
if "pending_agent" not in st.session_state:
    st.session_state.pending_agent = None
if "running_outside" not in st.session_state:
    st.session_state.running_outside = False

with st.expander("원인 분석에 결함 유형과 실측값을 함께 입력하는 방법"):
    st.caption("한 제품씩 질문 아래에 각 항목을 별도 줄로 입력하세요. 분류기가 제공한 유형은 생략할 수 있습니다. "
               "치수가 없으면 품질 등급을 보류합니다. 신뢰도와 이상점수는 실측값으로 입력하지 마세요.")
    st.code("불량이면 원인과 조치를 알려줘\n결함 유형: cut\n실측: 길이 12 px", language=None)

prompt = st.chat_input(
    "요청을 입력하세요 (예: 결함 위치 보여줘)",
    # accept_file=True, ## 1장이면 True
    accept_file='multiple', ## 1장이면 True
    file_type=["png", "jpg", "jpeg", "JPG", "JPEG", "bmp", "tif", "tiff"],
    key="chat_input_main",
)

# ✅ [추가] Running은 “밖에 떠도 된다” 했으니 여기서만 표시 (컨테이너 밖)
if st.session_state.get("running_outside", False):
    st.status("Running...", expanded=False)


if st.session_state.get("adaptive_training_running"):
    st.info(
        f"적응학습 진행 중: {st.session_state.get('adaptive_training_target', '')}\n\n"
        f"{st.session_state.get('adaptive_training_status', '')}"
    )

if st.session_state.get("adaptive_train_log"):
    with st.expander("학습 로그", expanded=True):
        st.code(st.session_state.adaptive_train_log)
# =========================
# 1) 입력 받았을 때: 유저 메시지를 messages에만 append → pending에 저장 → rerun
# =========================
if prompt is not None:
    # dict-like: text + files
    userinput = (prompt.text or "").strip()
    uploaded_files = list(prompt.files or [])  # 항상 list
    normalized_userinput = userinput.strip().lower()
    normalized_userinput = re.sub(r"^신규\s*카테고리명\s*:\s*", "", normalized_userinput)

    # ---- WinCLIP 검사 (일반/적응형): 상단 선택 + 이미지, 또는 "적응형 검사" · "winclip 검사" 키워드 + 이미지 ----
    if wc_bridge.wants_inspect(userinput, bool(uploaded_files)):
        _ensure_chat(userinput or "WinCLIP 검사")
        _ensure_new_session_if_new_upload(uploaded_files[0])
        paths = [save_uploaded_file(up) for up in uploaded_files]
        _post("user", userinput or "WinCLIP 검사", images=[{"path": p, "caption": os.path.basename(p)} for p in paths],
              attachments=paths)
        with st.spinner("WinCLIP 검사 중… (처음에는 모델을 불러옵니다)"):
            reply = wc_bridge.inspect(paths[0], os.path.basename(paths[0]), userinput)
        if len(paths) > 1:
            reply += f"\n\n※ WinCLIP 검사는 한 장씩 판정합니다. 첫 이미지만 판정했고 나머지 {len(paths) - 1}장은 건너뜁니다."
        _post("assistant", reply)
        st.rerun()

    # ---- WinCLIP 후속 채팅: 카테고리 선택 / "결함 위치 보여줘" / (적응형) "맞아 / 정상이야 / 결함이야 / 저장하지 마 / 왜?" ----
    if userinput and not uploaded_files:
        reply = wc_bridge.try_text(userinput)
        if reply is not None:
            _ensure_chat(userinput)
            _post("user", userinput)
            _post("assistant", reply)
            st.rerun()

    if uploaded_files:
        wc_bridge.abandon()  # 다른 이미지 분석으로 넘어가면 적응형 검수 대기 해제 (저장 안 함)

        # =========================================================
    # unknown 상태에서 "카테고리명처럼 보이는 입력"만 자동 적응학습
    # 예: fryum, macaroni2
    # 일반 요청(예: 결함 판정해줘, 결함 위치 보여줘)은 여기서 처리하지 않음
    # =========================================================
    detected_new_category = None
    if st.session_state.get("pending_unknown_imagepath") and userinput and not uploaded_files:
        # Free-form Korean registration intent is decided by the LLM.
        decision = agent.decide_adaptive_registration(userinput)
        print("ADAPTIVE REGISTRATION DECISION:", decision)
        if decision.get("is_registration"):
            detected_new_category = decision.get("category")
        elif decision.get("error"):
            # Only an unavailable/failed LLM falls back to the legacy parser.
            detected_new_category = adaptive.should_trigger_adaptive_training(userinput)

    if (
        st.session_state.get("pending_unknown_imagepath")
        and userinput
        and not uploaded_files
        and detected_new_category
    ):
        new_category = detected_new_category.strip().lower()
        unknown_imagepath = st.session_state.get("pending_unknown_imagepath")

        # 채팅방이 없으면 생성
        if not st.session_state.get("current_chat_id"):
            new_chat = st.session_state.history_manager.create_new_chat(title=new_category[:20])
            st.session_state.history_manager.save_chat(new_chat)
            st.session_state.current_chat_id = new_chat["id"]
            st.session_state.pending_select_id = new_chat["id"]

        # 사용자 메시지 저장/표시
        st.session_state.messages.append({
            "role": "user",
            "content": userinput,
            "images": []
        })

        st.session_state.history_manager.append_message(
            chat_id=st.session_state.current_chat_id,
            role="user",
            content=userinput,
            attachments=None,
        )

        try:
            # 1) unknown 이미지 버퍼에 저장
            saved, saved_path = adaptive.save_unknown_sample_to_buffer(new_category, unknown_imagepath)

            # 2) 현재 누적 개수 확인
            sample_count = adaptive.count_buffered_samples(new_category)

            # 3) 기준 미만이면 아직 학습 안 함
            if sample_count < MIN_ADAPTIVE_SAMPLES:
                if saved:
                    result_text = (
                        f"{new_category} 카테고리 샘플을 저장했습니다.\n"
                        f"현재 누적 이미지 수: {sample_count}장 / {MIN_ADAPTIVE_SAMPLES}장\n"
                        f"아직 적응학습은 수행하지 않습니다."
                    )
                else:
                    result_text = (
                        f"{new_category} 카테고리 샘플은 이미 저장되어 있습니다.\n"
                        f"현재 누적 이미지 수: {sample_count}장 / {MIN_ADAPTIVE_SAMPLES}장\n"
                        f"아직 적응학습은 수행하지 않습니다."
                    )

            # 4) 기준 이상이면 기존 적응학습 실행
            else:
                ok = run_adaptive_training(new_category)

                if ok:
                    result_text = (
                        f"{new_category} 카테고리 샘플 수가 기준에 도달했습니다.\n"
                        f"현재 누적 이미지 수: {sample_count}장 / {MIN_ADAPTIVE_SAMPLES}장\n"
                        f"적응학습이 완료되었습니다.\n"
                        f"이후부터는 해당 카테고리에 대해 분류 및 결함 탐지가 가능합니다."
                    )
                    st.session_state.pending_unknown_imagepath = None
                    st.session_state.pending_new_category_name = ""
                else:
                    result_text = (
                        f"{new_category} 카테고리 샘플 수가 기준에 도달하여 적응학습을 시도했지만 오류가 발생했습니다.\n"
                        f"현재 누적 이미지 수: {sample_count}장 / {MIN_ADAPTIVE_SAMPLES}장\n"
                        f"아래 학습 로그를 확인하세요."
                    )

        except Exception as e:
            result_text = f"샘플 저장 또는 적응학습 처리 중 오류가 발생했습니다: {e}"

        st.session_state.messages.append({
            "role": "assistant",
            "content": result_text,
            "images": []
        })

        agent_content = {
            "finaltext": result_text,
            "maskpath": None,
            "overlaypath": None,
            "segjson": None,
        }
        st.session_state.history_manager.append_message(
            chat_id=st.session_state.current_chat_id,
            role="agent",
            content=agent_content,
        )

        st.rerun()

    current_turn_uploaded = []
    print("CURRENT_TURN_UPLOADED:", current_turn_uploaded)
    print("CURRENT_TURN_EXISTS:", [(p, os.path.exists(p)) for p in current_turn_uploaded])
    print("LASTIMAGEPATH_AFTER_UPLOAD:", st.session_state.get("lastimagepath"))
    if uploaded_files:
        try:
            _ensure_new_session_if_new_upload(uploaded_files[0])
        except Exception:
            pass

        for up in uploaded_files:
            imagepath = save_uploaded_file(up)
            current_turn_uploaded.append(imagepath)

        # 이번 메시지에 첨부된 이미지들만 저장
        st.session_state.attached_imagepaths = current_turn_uploaded[:]

        # 후속 질문용 마지막 활성 이미지는 마지막 업로드로 갱신
        if current_turn_uploaded:
            st.session_state.lastimagepath = current_turn_uploaded[-1]
            # RGB(.png)/3D(.tiff)를 각각 세션에 기억 (융합 점수 재활용용)
            for _p in current_turn_uploaded:
                if str(_p).lower().endswith((".tiff", ".tif")):
                    st.session_state.last3dpath = _p
                elif str(_p).lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    st.session_state.lastrgbpath = _p

            # ✅ 새 이미지가 들어오면 이전 segmentation 결과물은 비움
            st.session_state.lastmaskpath = None
            st.session_state.lastsegjson = None
            st.session_state.lastimageforoverlay = None

    else:
        st.session_state.attached_imagepaths = []
        current_turn_uploaded = []

    attached = current_turn_uploaded[:]

    # 1. 채팅방이 선택되지 않았다면 자동으로 새 채팅 생성
    if not st.session_state.get("current_chat_id"):
         # 사용자 입력을 기반으로 새 채팅 객체 생성 (제목은 앞 20자, 없으면 기본값)
        new_chat = st.session_state.history_manager.create_new_chat(title=(userinput[:20] or "새로운 대화"))
        # 생성한 채팅을 히스토리에 저장 (목록에 보이도록 등록)
        st.session_state.history_manager.save_chat(new_chat)
        # 방금 생성한 채팅을 현재 활성 채팅으로 설정
        st.session_state.current_chat_id = new_chat["id"]
        # 사이드바에서도 해당 채팅이 선택된 상태로 보이도록 pending action 예약
        st.session_state.pending_select_id = new_chat["id"]


    # 2. 텍스트도 없고 첨부된 이미지도 없으면 경고
    if not userinput and not attached:
        with st.chat_message("assistant"):
            st.warning("이미지를 업로드하거나, 입력에 이미지 경로를 포함해 주세요.")
    else:
        # 첨부 이미지만 전송해도 일반 CHAT으로 빠지지 않도록 기본 분석 요청 생성
        finalinput = userinput or ("이 이미지의 결함 클래스를 분류해줘" if attached else "")

        # 사용자 메시지용 첨부 이미지 메타
        user_imgs = [{"path": p, "caption": os.path.basename(p)} for p in attached]

        # 화면/세션용 메시지 append
        st.session_state.messages.append({
            "role": "user",
            "content": finalinput,
            "images": user_imgs,
        })

        # History 저장
        st.session_state.history_manager.append_message(
            chat_id=st.session_state.current_chat_id,
            role="user",
            content=finalinput,
            attachments=attached if attached else None,
        )

        # 다음 rerun에서 agent 실행
        st.session_state.pending_agent = {
            "finalinput": finalinput,
            "attached": attached[:],
        }

        # Running 표시용
        st.session_state.running_outside = True

        # 유저 메시지 먼저 보이게 rerun
        st.rerun()


# Consume pending before execution to prevent duplicate runs after rerun.
pending = st.session_state.get("pending_agent")
if pending:
    st.session_state.pending_agent = None
    finalinput = pending.get("finalinput", "")
    attached = pending.get("attached", [])
    try:
        if attached:
            groups = agent.group_images_for_run(attached)
        else:
            last_image = st.session_state.get("lastimagepath")
            last_group = st.session_state.get("lastimagegroup") or []
            groups = [last_group] if last_image and last_image in last_group else [[last_image]] if last_image else [[]]
        results, texts, images = [], [], []
        ui.clear_analysis_panel()
        for index, group in enumerate(groups, start=1):
            group = [path for path in group if path]
            request = agent.AnalysisRequest(
                usertext=finalinput, imagepaths=group, allow_item_fields=len(groups) == 1,
                chat_id=st.session_state.current_chat_id,
                explain_on=st.session_state.get("explain_enabled", False),
                review_on=st.session_state.get("review_enabled", False),
                auto_save=st.session_state.get("auto_save_enabled", False))
            fusion = any(word in finalinput.lower() for word in ("융합", "종합", "둘 다", "둘다", "fusion", "2d와 3d", "2d/3d"))
            if ENABLE_MVTEC3D and fusion and st.session_state.get("lastrgbpath") and st.session_state.get("last3dpath"):
                request.imagepaths = [st.session_state.lastrgbpath]
                request.pointcloud = st.session_state.last3dpath
            ui.clear_analysis_panel()
            completed = None
            for event in agent.stream_analysis(request):
                ui.consume_analysis_event(event)
                if event.kind == "memory":
                    st.session_state.review_status_ph.info("🧠 유의미한 대화를 자동 기억하고 있습니다.")
                elif event.kind == "completed":
                    completed = event.data["result"]
            if completed is None:
                raise RuntimeError("에이전트가 최종 결과를 반환하지 않았습니다.")
            result = completed.as_dict()
            results.append(result)
            outputtext = result["finaltext"]
            current_image = result.get("imagepath")
            if current_image:
                st.session_state.lastimagepath = current_image
                st.session_state.lastimagegroup = result.get("imagepaths") or [current_image]
            st.session_state.pending_unknown_imagepath = current_image if result.get("category") == "unknown" else None
            st.session_state.lastoutputtext = outputtext
            st.session_state.lastmaskpath = result.get("maskpath")
            st.session_state.lastsegjson = result.get("segjson")
            st.session_state.lastimageforoverlay = current_image
            warning = result.get("review_warning") or result.get("memory_warning")
            if warning:
                st.session_state.review_status_ph.warning(warning)
            elif result.get("review_verdict") == "SKIPPED_4D":
                st.session_state.review_status_ph.info("보고서 원문 보존을 위해 검수 재작성을 생략했습니다.")
            elif result.get("review_enabled"):
                st.session_state.review_status_ph.info(f"🛡️ 검수 적용됨: {result.get('review_verdict', 'UNKNOWN')}")
            else:
                st.session_state.review_status_ph.empty()
            if result.get("review_report") and result.get("review_verdict") != "UNKNOWN":
                st.session_state.messages.append({"role": "assistant", "content": result["review_report"],
                                                 "images": [], "is_review_report": True})
            heading = ""
            if group:
                suffix = f" 외 {len(group)-1}장 (한 제품 {len(group)}뷰)" if len(group) > 1 else ""
                heading = f"### 이미지 {index}: {os.path.basename(group[0])}{suffix}\n\n"
            texts.append(heading + outputtext)
            if result.get("task") == "SEG":
                for key, caption in (("maskpath", "Segmentation Mask"), ("overlaypath", "Overlay Result"), ("heatmappath", "Anomaly Heatmap")):
                    path = result.get(key)
                    if path and os.path.exists(path) and not any(item["path"] == path for item in images):
                        images.append({"path": path, "caption": f"{caption} #{index}"})
            append_recent_log({"userinput": finalinput, "imagepath": current_image, "outputtext": outputtext,
                               "task": result.get("task"), "category": result.get("category"), "source": result.get("source"),
                               "maskpath": result.get("maskpath"), "overlaypath": result.get("overlaypath"),
                               "segjson": result.get("segjson"), "category_pred": result.get("category_pred"),
                               "categoryconf_pred": result.get("categoryconf_pred"), "category_mismatch": result.get("category_mismatch")})
        combined_text = "\n\n---\n\n".join(texts)
        last = results[-1]
        message = {"role": "assistant", "content": combined_text, "images": images,
                   "task": last.get("task"), "category": last.get("category"),
                   "is_rag_saved": all(result.get("is_rag_saved", False) for result in results),
                   "results": results}
        if len(results) == 1 and last.get("maskpath") and last.get("imagepath"):
            message["dynamic_seg_ctx"] = {"mask": last["maskpath"], "origin": last["imagepath"]}
        st.session_state.messages.append(message)
        content = {"finaltext": combined_text, "maskpath": last.get("maskpath"), "overlaypath": last.get("overlaypath"),
                   "segjson": last.get("segjson"), "images": images, "results": results,
                   "task": last.get("task"), "category": last.get("category"), "is_rag_saved": message["is_rag_saved"]}
        if message.get("dynamic_seg_ctx"):
            content["dynamic_seg_ctx"] = message["dynamic_seg_ctx"]
        st.session_state.history_manager.append_message(chat_id=st.session_state.current_chat_id, role="agent", content=content)
        if "titled_chats" not in st.session_state:
            st.session_state.titled_chats = set()
        user_turns = sum(item["role"] == "user" for item in st.session_state.messages)
        if user_turns == 1 and st.session_state.current_chat_id not in st.session_state.titled_chats:
            try:
                title = agent.generate_chat_title(finalinput, combined_text)
                st.session_state.history_manager.update_chat_title(st.session_state.current_chat_id, title)
                st.toast(f"대화 주제가 설정되었습니다: {title}")
            except Exception as exc:
                print(f"제목 업데이트 실패: {exc}")
            st.session_state.titled_chats.add(st.session_state.current_chat_id)
    except Exception as exc:
        st.exception(exc)
        error_text = f"에러: {exc}"
        st.session_state.messages.append({"role": "assistant", "content": error_text, "images": []})
        st.session_state.history_manager.append_message(chat_id=st.session_state.current_chat_id, role="agent", content=error_text)
    finally:
        st.session_state.attached_imagepaths = []
        st.session_state.running_outside = False
        st.session_state.is_troubleshooting_running = False
    # Keep rerun outside finally so it cannot mask execution errors.
    st.rerun()
