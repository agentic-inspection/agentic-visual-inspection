"""Streamlit 화면 컴포넌트. 추론·학습 프로세스는 실행하지 않습니다."""
from __future__ import annotations

import os
import io
import re
import glob
import random
import base64
import html
from datetime import datetime, timedelta
from typing import Optional
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

try:
    import tifffile
except ImportError:
    tifffile = None

RT_STATE = {"IDLE": 0, "RUNNING": 1, "ALERT": 2, "STOPPED": 3}


def make_overlay_with_alpha(imagepath: str, rgbmaskpath: str, alpha: float) -> Image.Image:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    img = Image.open(imagepath).convert("RGB")
    mask = Image.open(rgbmaskpath).convert("RGB")

    if mask.size != img.size:
        mask = mask.resize(img.size, resample=Image.NEAREST)

    imgnp = np.array(img).astype(np.float32)
    masknp = np.array(mask).astype(np.float32)

    # Expect seginfer rgbmask uses red for defect (255,0,0)
    defect = (masknp[..., 0] > 0) & (masknp[..., 1] == 0) & (masknp[..., 2] == 0)
    defect = defect.astype(np.float32)[..., None]

    color = np.array([255.0, 0.0, 0.0], dtype=np.float32)[None, None, :]
    a = alpha * defect
    out = imgnp * (1.0 - a) + color * a
    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


@st.cache_data(show_spinner=False)
def make_tiff_projection(tiff_path: str, file_mtime_ns: int):
    """Convert organized XYZ TIFF data into a coloured top-view projection."""
    del file_mtime_ns
    data = np.asarray(tifffile.imread(tiff_path) if tifffile is not None else Image.open(tiff_path))
    data = np.squeeze(data)
    if data.ndim == 3 and data.shape[-1] >= 3:
        xyz = data[..., :3].astype(np.float32, copy=False)
        values = xyz[..., 2]
        valid = np.isfinite(xyz).all(axis=-1) & np.any(np.abs(xyz) > 1e-12, axis=-1)
        label = "Z-height projection"
    elif data.ndim == 3 and data.shape[0] >= 3:
        xyz = np.moveaxis(data[:3], 0, -1).astype(np.float32, copy=False)
        values = xyz[..., 2]
        valid = np.isfinite(xyz).all(axis=-1) & np.any(np.abs(xyz) > 1e-12, axis=-1)
        label = "Z-height projection"
    elif data.ndim == 2:
        values = data.astype(np.float32, copy=False)
        valid = np.isfinite(values)
        label = "TIFF intensity projection"
    else:
        raise ValueError(f"지원하지 않는 TIFF 배열 형상입니다: {tuple(data.shape)}")
    valid_values = values[valid]
    if valid_values.size == 0:
        raise ValueError("표시할 수 있는 유효 3D 포인트가 없습니다.")
    low, high = np.percentile(valid_values, [2.0, 98.0])
    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError("TIFF 값 범위를 계산할 수 없습니다.")
    if high <= low:
        high = low + 1.0
    normalized = np.where(valid, np.clip((values - low) / (high - low), 0.0, 1.0), 0.0)
    red = np.clip(2.0 * normalized - 0.5, 0.0, 1.0)
    green = np.clip(2.0 * normalized, 0.0, 1.0)
    blue = np.clip(1.5 - 2.0 * normalized, 0.0, 1.0)
    projection = np.stack([red, green, blue], axis=-1)
    projection[~valid] = 0.0
    projection = (projection * 255.0).astype(np.uint8)
    info = (f"{label} · shape={tuple(data.shape)} · valid={int(valid.sum()):,}/"
            f"{int(valid.size):,} · range={float(valid_values.min()):.4g}~{float(valid_values.max()):.4g}")
    return projection, info


def render_uploaded_image(path: str, caption: str = "", width: int = 220) -> None:
    """Render regular images and a colour projection for 3D TIFF uploads."""
    if str(path).lower().endswith((".tiff", ".tif")):
        try:
            projection, info = make_tiff_projection(path, os.stat(path).st_mtime_ns)
            st.image(projection, caption=caption or os.path.basename(path), width=width, clamp=True)
            st.caption(f"📦 3D→2D {info}")
        except Exception as exc:
            st.caption(f"📦 3D 포인트클라우드: {os.path.basename(path)}")
            st.warning(f"TIFF 미리보기 생성 실패: {exc}")
    else:
        st.image(path, caption=caption, width=width)


def _rt_init_state():
    # =========================
    # Realtime state machine
    # =========================
    if "rt_state" not in st.session_state:
        st.session_state.rt_state = RT_STATE["IDLE"]

    # =========================
    # Time-series streaming
    # =========================
    if "ts_records" not in st.session_state:
        st.session_state.ts_records = []

    if "ts_cursor" not in st.session_state:
        st.session_state.ts_cursor = 0

    # =========================
    # Timing control
    # =========================
    if "rt_interval" not in st.session_state:
        st.session_state.rt_interval = 10

    if "rt_last_ts" not in st.session_state:
        st.session_state.rt_last_ts = 0.0

    # =========================
    # Event buffer
    # =========================
    if "rt_events" not in st.session_state:
        st.session_state.rt_events = []  # list of dicts


def _rt_build_pool():
    good_dir = "/opt/agentic-visual-inspection/external/VisA_pytorch/1cls/candle/test/good"
    bad_dir  = "/opt/agentic-visual-inspection/external/VisA_pytorch/1cls/candle/test/bad"
    good_imgs = glob.glob(os.path.join(good_dir, "*.JPG")) + glob.glob(os.path.join(good_dir, "*.jpg"))
    bad_imgs  = glob.glob(os.path.join(bad_dir, "*.JPG")) + glob.glob(os.path.join(bad_dir, "*.jpg"))

    pool = [(p, False) for p in good_imgs] + [(p, True) for p in bad_imgs]  # (path, is_bad_folder)
    random.shuffle(pool)
    return pool


def build_timeseries_scenario():
    pool = _rt_build_pool()
    base = datetime.now()

    records = []
    for i, (path, _) in enumerate(pool):
        records.append({
            "ts": base + timedelta(seconds=i * 2),
            "image_path": path,
        })
    return records


def _rt_thumb_data_uri(path: str, size: int = 44) -> Optional[str]:
    """
    로컬 이미지를 thumbnail로 줄인 뒤 data URI로 반환.
    rerun마다 다시 인코딩하지 않도록 세션 캐시 사용.
    """
    if not path:
        return None

    if "rt_thumb_cache" not in st.session_state:
        st.session_state.rt_thumb_cache = {}

    cache_key = f"{path}__{size}"
    if cache_key in st.session_state.rt_thumb_cache:
        return st.session_state.rt_thumb_cache[cache_key]

    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail((size, size))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=75)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        uri = f"data:image/jpeg;base64,{b64}"
        st.session_state.rt_thumb_cache[cache_key] = uri
        return uri
    except Exception:
        return None


def _rt_render_lane(events, interval_sec: int):
    """
    최근 이벤트 썸네일들이 좌->우로 흐르는 레인.
    (Streamlit 위젯 상태를 건드리지 않고 HTML만 렌더링)
    """
    last = events[-10:]
    items_html = ""

    for i, ev in enumerate(last):
        defect = bool(ev.get("defect"))
        border = "#ef4444" if defect else "#22c55e"
        label = html.escape(os.path.basename(ev.get("path", "")))
        delay = max(0, (len(last) - 1 - i)) * 0.8

        uri = _rt_thumb_data_uri(ev.get("path", ""), size=44)
        if uri is None:
            # fallback: colored block
            items_html += (
                f'<div class="item" style="--b:{border}; --d:{delay}s" title="{label}">'
                f'  <div class="fallback"></div>'
                f"</div>"
            )
        else:
            items_html += (
                f'<div class="item" style="--b:{border}; --d:{delay}s" title="{label}">'
                f'  <img class="thumb" src="{uri}" />'
                f"</div>"
            )

    duration = max(8, int(interval_sec))

    components.html(
        f"""
        <style>
          .lane {{
            position: relative;
            height: 74px;
            border-radius: 16px;
            border: 1px solid rgba(255,255,255,0.10);
            background: rgba(17,24,39,0.55);
            overflow: hidden;
          }}

          .item {{
            position: absolute;
            top: 50%;
            transform: translateY(-50%);
            width: 54px;
            height: 54px;
            border-radius: 14px;
            border: 2px solid var(--b);
            background: rgba(0,0,0,0.20);
            display: flex;
            align-items: center;
            justify-content: center;
            animation: move {duration}s linear infinite;
            animation-delay: calc(-1 * var(--d));
            box-shadow: 0 10px 22px rgba(0,0,0,0.28);
          }}

          .thumb {{
            width: 48px;
            height: 48px;
            border-radius: 12px;
            object-fit: cover;
          }}

          .fallback {{
            width: 48px;
            height: 48px;
            border-radius: 12px;
            background: rgba(255,255,255,0.10);
          }}

          @keyframes move {{
            0%   {{ left: -70px; opacity: 0.0; }}
            8%   {{ opacity: 1.0; }}
            92%  {{ opacity: 1.0; }}
            100% {{ left: calc(100% + 70px); opacity: 0.0; }}
          }}
        </style>
        <div class="lane">{items_html}</div>
        """,
        height=90,
    )


def demote_markdown_headers(text: str) -> str:
    """
    우측 패널 가독성을 위해 H1(#), H2(##), H3(###) 헤더를 H4(####) 이하로 축소
    """
    if not text:
        return ""
    # # Header -> #### Header
    text = re.sub(r'^(# )\s*', '#### ', text, flags=re.MULTILINE)
    # ## Header -> ##### Header
    text = re.sub(r'^(## )\s*', '##### ', text, flags=re.MULTILINE)
    # ### Header -> ###### Header
    text = re.sub(r'^(### )\s*', '###### ', text, flags=re.MULTILINE)
    return text


def render_toolbar(*, demo=False):
    c1, c2, c3, c4 = st.columns([2.4, 1.2, 1.0, 1.2], vertical_alignment="center")

    with c1:
        mode = st.radio(
            "모드",
            ["💬 채팅", "🚨 실시간 이상탐지"],
            horizontal=True,
            label_visibility="collapsed",
            key="__mode_select__",
        )
        # WinCLIP 검사: 일반(메모리 읽기 전용) / 적응형(검수로 메모리·기준 갱신). 끔이어도 "적응형 검사해줘" ·
        # "winclip 검사해줘"와 함께 이미지를 올리면 실행. 고르면 채팅에 올린 이미지를 WinCLIP으로 판정 (에이전트 검사 대신)
        names = {"끔": "off", "일반": "general", "적응형": "adaptive"}
        cur = {v: k for k, v in names.items()}.get(st.session_state.get("wc_mode", "off"), "끔")
        picked = st.segmented_control("🧪 WinCLIP 검사", list(names), default=cur, key="wc_mode_top",
                                      disabled=(mode != "💬 채팅"))
        st.session_state.wc_mode = names.get(picked or "끔", "off")
        st.session_state.adaptive_enabled = st.session_state.wc_mode != "off"

    with c2:
        # CHAT MODE에서만 의미있게 보이도록: 실시간 모드일 땐 disabled
        st.session_state.review_enabled = st.toggle(
            "검수 활성화",
            value=st.session_state.get("review_enabled", False),
            key="review_toggle_top",
            help="트러블슈팅 보고서는 근거와 조치 원문을 보존하기 위해 검수 재작성을 생략합니다.",
            disabled=demo or (mode != "💬 채팅"),
        )
        # 설명 토글 추가
        st.session_state.explain_enabled = st.toggle(
            "상세 설명(RAG)",
            value=st.session_state.get("explain_enabled", False),
            key="explain_toggle_top",
            disabled=demo or (mode != "💬 채팅"),
        )

        st.session_state.auto_save_enabled = st.toggle(
            "자동 기억(Auto RAG)",
            value=st.session_state.get("auto_save_enabled", False),
            disabled=demo or (mode != "💬 채팅"),
            help="AI가 대화의 가치를 스스로 판단하여 유의미한 사례를 DB에 자동 저장합니다."
        )

    with c3:
        pdf_build_clicked = st.button(
            "📄 PDF 생성",
            key="pdf_build_top",
            use_container_width=True,
            disabled=demo or (mode != "💬 채팅"),
        )

    with c4:
        pdf_bytes = st.session_state.get("last_report_pdf")
        if pdf_bytes and mode == "💬 채팅":
            sid = st.session_state.get("report_session_id") or "session"
            st.download_button(
                label="PDF 다운로드",
                data=pdf_bytes,
                file_name=f"report_{sid}.pdf",
                mime="application/pdf",
                key="pdf_download_top",
                use_container_width=True,
            )
        else:
            st.button("PDF 다운로드", disabled=True, use_container_width=True)

    # ✅ 상태표시(검수 결과 등)는 툴바 아래에 두는 게 자연스럽다
    st.session_state.review_status_ph = st.empty()
    return mode, pdf_build_clicked



def render_sidebar(*, demo=False):
    with st.sidebar:
        st.markdown("### Chat History")

        saved_chats_sidebar = st.session_state.history_manager.load_all_chats()

        # (선택) 검색창: 제목/내용 검색은 나중에 붙이고, 일단 제목 필터만
        q = st.text_input("Search", value="", placeholder="Search chats", label_visibility="collapsed")

        # 새 대화 버튼을 상단에
        def _on_click_new_chat():
            new_chat = st.session_state.history_manager.create_new_chat()
            st.session_state.history_manager.save_chat(new_chat)
            st.session_state.pending_select_id = new_chat["id"]
            st.session_state.pending_action = ("new_chat", new_chat["id"])

        st.button("➕ New chat", use_container_width=True, on_click=_on_click_new_chat)
        st.divider()

        # pending_select_id 반영 (기존 로직 유지)
        if "pending_select_id" in st.session_state:
            st.session_state.current_chat_id = st.session_state.pop("pending_select_id")

        # 검색 필터
        chats = saved_chats_sidebar
        if q.strip():
            qq = q.strip().lower()
            chats = [c for c in chats if (c.get("title","").lower().find(qq) >= 0)]

        # 최신이 위로 오게(원하면)
        # createdAt이 ISO라면 문자열 정렬로도 대충 최신순이 맞음
        chats = sorted(chats, key=lambda x: x.get("createdAt",""), reverse=True)

        def _chat_label(c):
            title = (c.get("title") or "Untitled").strip()
            if len(title) > 24:
                title = title[:24] + "…"
            # ChatGPT는 시간표시 안하는 편이라 깔끔하게 제목만 추천
            return title

        # ✅ 선택된 채팅 하이라이트용 CSS (Streamlit 버튼을 "그럴듯하게" 만들기)
        st.markdown(
            """
            <style>
              /* 사이드바 버튼 간격/모양 */
              section[data-testid="stSidebar"] .stButton > button {
                text-align: left;
                justify-content: flex-start;
                border-radius: 10px;
                padding: 0.55rem 0.75rem;
                font-size: 0.92rem;
              }
              /* hover */
              section[data-testid="stSidebar"] .stButton > button:hover {
                border-color: rgba(0,0,0,0.18);
              }
            </style>
            """,
            unsafe_allow_html=True,
        )

        # ✅ 대화 리스트 (버튼 목록)
        list_box = st.container()

        with list_box:
            if not chats:
                st.caption("No chats")
            else:
                for c in chats:
                    cid = c["id"]
                    label = _chat_label(c)

                    is_selected = (cid == st.session_state.get("current_chat_id"))
                    prefix = "🟦 " if is_selected else "   "
                    btn_key = f"chat_btn_{cid}"
                    del_key = f"delete_chat_{cid}"

                    col1, col2 = st.columns([5, 1])

                    with col1:
                        if st.button(prefix + label, key=btn_key, use_container_width=True):
                            print("CLICKED:", cid, "CURRENT:", st.session_state.get("current_chat_id"))
                            if cid != st.session_state.get("current_chat_id"):
                                st.session_state.pending_action = ("load_chat", cid)
                                st.rerun()

                    with col2:
                        if st.button("🗑️", key=del_key, use_container_width=True):
                            st.session_state.pending_action = ("delete_chat", cid)
                            st.rerun()


        # =========================
        # RAG DB 디버그 뷰어 (사이드바)
        # =========================
        st.divider()
        if demo:
            return
        with st.expander("🛠️ RAG DB 관리자 뷰어"):
            if st.button("DB 데이터 불러오기", use_container_width=True):
                try:
                    import chromadb
                    import pandas as pd

                    # DB 클라이언트 연결
                    client = chromadb.PersistentClient(path=os.path.abspath("./chroma_db"))
                    col = client.get_collection("past_chat_history")

                    # 전체 데이터 가져오기
                    db_data = col.get()
                    total_count = len(db_data['ids'])

                    st.metric("총 저장된 대화 수", f"{total_count} 건")

                    if total_count > 0:
                        # 메타데이터를 판다스 데이터프레임으로 변환하여 표출
                        df = pd.DataFrame(db_data['metadatas'])
                        df.insert(0, 'id', db_data['ids']) # ID 컬럼 맨 앞으로
                        st.dataframe(df, use_container_width=True)

                        # 가장 최근 문서의 원본 텍스트 살짝 보기
                        st.caption("🔍 최근 저장된 통합 텍스트(Document) 미리보기")
                        st.code(db_data['documents'][-1][:300] + "...")
                except Exception as e:
                    st.error(f"DB 조회 실패: {e}")



def render_chat_messages(main_col, agent):
    with main_col:
        chat_scroll = st.container(height=600)
        with chat_scroll:
            # 기존에 선언되어 있던 대화 렌더링 루프 코드를 그대로 이 안으로 밀어 넣습니다.
            for idx, m in enumerate(st.session_state.messages):
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])

                    # 2. 이미지 출력 (기본 static 이미지들)
                    if "images" in m and m["images"]:
                        for img_info in m["images"]:
                            path = img_info.get("path")
                            caption = img_info.get("caption", "")

                            if path and os.path.exists(path):
                                render_uploaded_image(path, caption=caption, width=220)

                            else:
                                if path:
                                    st.caption(f"⚠️ 이미지를 찾을 수 없습니다: {path}")

                    # 3. [추가됨] 동적 오버레이 컨트롤 (History에서도 작동)
                    # 메시지 객체에 dynamic_seg_ctx가 있다면 슬라이더와 오버레이를 그립니다.
                    if "dynamic_seg_ctx" in m:
                        ctx = m["dynamic_seg_ctx"]
                        f_mask = ctx["mask"]
                        f_origin = ctx["origin"]

                        # 파일 존재 재확인
                        if os.path.exists(f_mask) and os.path.exists(f_origin):
                            st.divider()
                            st.caption("🔍 오버레이 분석 (Alpha 조정 가능)")

                            # 고유 키 생성 (msg_index + timestamp 등 활용 가능하나 여기선 idx 사용)
                            slider_key = f"history_alpha_slider_{idx}"

                            # ✅ 위젯에서만 기본값(0.5)을 설정하고, key 로 상태를 관리하게 둠
                            alpha_val = st.slider(
                                "Overlay Alpha",
                                0.0, 1.0,
                                0.5,              # 기본값
                                step=0.05,
                                key=slider_key    # 이 key로 Streamlit이 상태를 자동 관리
                            )


                            try:
                            # 유틸리티 함수 호출하여 이미지 합성
                                overlay_img = make_overlay_with_alpha(f_origin, f_mask, alpha_val)

                                c1, c2 = st.columns(2)
                                with c1:
                                    st.image(f_origin, caption="Original", width=260)
                                with c2:
                                    st.image(overlay_img, caption=f"Overlay (alpha={alpha_val:.2f})", width=260)

                            except Exception as e:
                                st.error(f"오버레이 생성 실패: {e}")

                    # 4. 대화 저장 버튼 (AI 응답에만 표시)
                if m["role"] == "assistant" and not m.get("is_review_report") and m.get("task"):
                        # 이미 자동 저장된 대화라면 버튼을 숨기고 안내 문구만 표시
                        if m.get("is_rag_saved"):
                            st.caption("RAG DB에 이미 저장된 대화입니다")
                        else:
                            user_content = ""
                            turn_images = []

                            # 1) 직전 턴이 사용자라면 텍스트 추출
                        for previous in reversed(st.session_state.messages[:idx]):
                            if previous["role"] == "user":
                                user_content = previous["content"]
                                break

                            # 2) 현재 위치부터 역순 탐색하여 가장 최근 이미지 경로 찾기
                            for i in range(idx - 1, -1, -1):
                                temp_msg = st.session_state.messages[i]
                                if temp_msg["role"] == "user" and temp_msg.get("images"):
                                    turn_images = [img.get("path") for img in temp_msg["images"] if img.get("path")]
                                    break

                            # 3) UI 버튼 및 동작
                            # st.empty()를 사용해 버튼 공간을 확보하고, 저장 중 스피너를 보여주기 좋게 만듭니다.
                            save_ph = st.empty()
                            if save_ph.button("💾 이 대화 RAG에 저장하기", key=f"save_rag_{idx}"):
                                chat_id = st.session_state.get("current_chat_id", "unknown_chat")

                                # 저장해둔 힌트 데이터를 꺼냅니다. (없으면 UNKNOWN)
                                hint_task = m.get("task", "UNKNOWN")
                                hint_category = m.get("category", "unknown")

                                with st.spinner("LLM 포맷팅 및 BGE-M3 임베딩 중... ⏳"):
                                    success = agent.save_conversation_turn_for_rag(
                                        user_text=user_content,
                                        ai_text=m["content"],
                                        chat_id=chat_id,
                                        image_paths=turn_images,
                                        hint_task=hint_task,
                                        hint_category=hint_category
                                    )

                                if success:
                                    st.toast("대화가 성공적으로 RAG에 임베딩 및 저장되었습니다! ✅")
                                    # 저장 후 상태 업데이트 (새로고침 시 버튼 사라짐)
                                    m["is_rag_saved"] = True
                                    st.rerun()
                                else:
                                    st.error("RAG 저장 중 오류가 발생했습니다. 터미널 로그를 확인해주세요.")



RIGHT_PANEL_NAMES = {"trouble": "🤖 에이전트 분석룸", "adaptive": "🧪 WinCLIP 검사"}


def render_right_panel(right_col, adaptive_panel):
    """오른쪽 패널: 마지막으로 실행한 기능(트러블슈팅 / 적응형 검사)을 보여줌. 둘 다 있으면 위에서 전환."""
    ss = st.session_state
    has_trouble = bool(ss.get("is_troubleshooting_running") or ss.get("trouble_quality") or ss.get("trouble_cause"))
    has_adaptive = bool(ss.get("wc_engine_loaded"))
    view = ss.get("right_panel_view") or ("adaptive" if has_adaptive and not has_trouble else "trouble")
    with right_col:
        if has_trouble and has_adaptive:
            # key 없이 index로만 제어: 기능 실행 시 right_panel_view를 바꾸면 그쪽으로 넘어감
            options = list(RIGHT_PANEL_NAMES)
            picked = st.radio("오른쪽 패널", options, index=options.index(view), horizontal=True,
                              format_func=RIGHT_PANEL_NAMES.get, label_visibility="collapsed")
            if picked and picked != view:
                ss.right_panel_view = view = picked
    if view == "adaptive":
        with right_col:
            adaptive_panel()
    else:
        render_troubleshooting_panel(right_col)


def render_troubleshooting_panel(right_col):
    with right_col:
        st.markdown("### 🤖 에이전트 분석룸")

        # CASE A: 트러블슈팅 에이전트들이 실시간으로 분석을 진행 중인 상태
        if st.session_state.is_troubleshooting_running:
            st.markdown("#### ⚡ 트러블슈팅 근거 분석 진행 중")

            # 실시간 분석창 전용 컨테이너 (여기에 로그가 실시간으로 쌓임)
            expert_view = st.container(height=520)
            with expert_view:
                if not st.session_state.expert_log:
                    st.caption("공정 분석 에이전트들을 깨우는 중...")
                for log in st.session_state.expert_log:
                    with st.chat_message(log["name"], avatar=log["avatar"]):
                        st.markdown(f"**[{log['name']} 에이전트]**")
                        # 에이전트 실시간 로그 헤더 축소
                        st.markdown(demote_markdown_headers(log["text"]))

        # CASE B: 분석이 완료되어 사용자가 자유롭게 결과와 RAG 문서를 조회하는 상태
        else:
            if st.session_state.trouble_quality or st.session_state.trouble_cause:
                tab_q, tab_c, tab_h, tab_g, tab_d = st.tabs([
                    "📏 품질 검사", "⚙️ 원인 분석", "📜 조치 이력", "🛠️ 조치 지침", "📋 분석 기록"
                ])

                with tab_q:
                    with st.container(height=530):
                        st.info(demote_markdown_headers(st.session_state.trouble_quality))
                        with st.expander("📄 참조 품질 합격 기준서 (RAG 원본)", expanded=True):
                            # RAG 원본 문서 헤더 축소 적용
                            st.markdown(demote_markdown_headers(st.session_state.rag_quality_doc))

                with tab_c:
                    with st.container(height=530):
                        st.warning(demote_markdown_headers(st.session_state.trouble_cause))
                        with st.expander("📄 참조 공정 매뉴얼 (RAG 원본)", expanded=True):
                            st.markdown(demote_markdown_headers(st.session_state.rag_cause_doc))

                with tab_h:
                    with st.container(height=530):
                        st.success(demote_markdown_headers(st.session_state.trouble_history))
                        with st.expander("📄 참조 과거 정비 조치 이력 (RAG 원본)", expanded=True):
                            st.markdown(demote_markdown_headers(st.session_state.rag_history_doc))

                with tab_g:
                    with st.container(height=530):
                        st.markdown(demote_markdown_headers(st.session_state.trouble_guide))
                        with st.expander("📄 참조 엔지니어 가이드 SOP (RAG 원본)", expanded=True):
                            st.markdown(demote_markdown_headers(st.session_state.rag_guide_doc))

                with tab_d:
                    with st.container(height=530):
                        st.markdown("#### 💬 분석 순서")
                        for log in st.session_state.expert_log:
                            with st.chat_message(log["name"], avatar=log["avatar"]):
                                st.markdown(f"**[{log['name']} 에이전트]**")
                                st.markdown(demote_markdown_headers(log["text"]))
            else:
                st.caption("트러블슈팅 미션 가동 시 전문가 에이전트의 실시간 RAG 조회가 여기에 표시됩니다.")





def render_realtime_view(step_once, rerun):
    st.subheader("🚨 실시간 이상탐지 (CANDLE)")

    c1, c2, c3 = st.columns([1.2, 1.2, 2.6])

    # =========================
    # Control buttons
    # =========================
    with c1:
        if st.button("▶ 시작", use_container_width=True):
            st.session_state.ts_records = build_timeseries_scenario()
            st.session_state.ts_cursor = 0
            st.session_state.rt_last_ts = 0.0
            st.session_state.rt_state = RT_STATE["RUNNING"]

        if st.button("⏹ 중지", use_container_width=True):
            st.session_state.rt_state = RT_STATE["STOPPED"]

    # =========================
    # Interval control
    # =========================
    with c2:
        st.slider(
            "입력 간격(초)",
            1,
            30,
            int(st.session_state.rt_interval),
            key="rt_interval",
        )

    # =========================
    # Realtime lane
    # =========================
    with c3:
        st.caption("최근 이벤트 (좌→우 이동)")
        _rt_render_lane(
            st.session_state.rt_events,
            int(st.session_state.rt_interval),
        )

    # =========================
    # ALERT state (defect)
    # =========================
    if st.session_state.rt_state == RT_STATE["ALERT"]:
        st.error("🚨 불량 감지 – 공정을 어떻게 할까요?")

        a1, a2 = st.columns(2)
        with a1:
            if st.button("⏹ 중단", use_container_width=True):
                st.session_state.rt_state = RT_STATE["STOPPED"]

        with a2:
            if st.button("▶ 계속 실행", use_container_width=True):
                st.session_state.rt_state = RT_STATE["RUNNING"]

    # =========================
    # Event list
    # =========================
    st.divider()
    st.caption("최근 결과 (최대 30개)")

    for ev in reversed(st.session_state.rt_events):
        icon = "🔴" if ev.get("defect") else "🟢"
        fname = os.path.basename(ev.get("path", ""))

        st.markdown(f"{icon} `{ev.get('time','')}` **{fname}**")

        with st.expander("결과 보기", expanded=False):
            p = ev.get("path", "")
            if p and os.path.exists(p):
                st.image(p, caption=fname, width=240)
            st.code(ev.get("result", ""))

    # =========================
    # Streaming tick
    # =========================
    if st.session_state.rt_state == RT_STATE["RUNNING"]:
        step_once()
        rerun()

    st.stop()


def clear_analysis_panel():
    st.session_state.is_troubleshooting_running = False
    st.session_state.expert_log = []
    for key in ("trouble_quality", "trouble_cause", "trouble_history", "trouble_guide",
                "rag_quality_doc", "rag_cause_doc", "rag_history_doc", "rag_guide_doc"):
        st.session_state[key] = ""


def consume_analysis_event(event):
    """Display public events without knowing LangGraph's raw stream format."""
    if event.kind == "routing" and event.data.get("task") == "TROUBLESHOOT":
        st.session_state.is_troubleshooting_running = True
        st.session_state.right_panel_view = "trouble"
    elif event.kind == "expert":
        role = event.data["role"]
        text = event.data.get("text", "")
        field = {"quality": "quality", "cause": "cause", "history": "history", "guide": "guide"}[role]
        st.session_state["trouble_" + field] = text
        st.session_state["rag_" + field + "_doc"] = event.data.get("rag_doc", "")
        st.session_state.expert_log.append({"name": event.data["name"], "avatar": event.data["avatar"], "text": text})
    if st.session_state.get("is_troubleshooting_running") and "right_panel_placeholder" in st.session_state:
        with st.session_state.right_panel_placeholder.container():
            st.markdown("#### ⚡ 트러블슈팅 근거 분석 진행 중")
            with st.container(height=520):
                for log in st.session_state.expert_log:
                    with st.chat_message(log["name"], avatar=log["avatar"]):
                        st.markdown(f"**[{log['name']} 에이전트]**")
                        st.markdown(demote_markdown_headers(log["text"]))
