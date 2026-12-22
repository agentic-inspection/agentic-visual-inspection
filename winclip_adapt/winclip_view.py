"""Streamlit 화면: 🧪 적응형 검사 (WinCLIP · VisA capsules).

이미지 업로드 → 판정 → 채팅으로 검수 → 메모리/threshold 갱신 → 업로드 칸이 비워져 다음 이미지 업로드.
stapp에서: import winclip_view; winclip_view.render()
"""
from __future__ import annotations

import os
import time

import pandas as pd
import streamlit as st

import wc_config as config
from wc_engine import Engine, Inspection
from wc_review import parse

UPLOAD_DIR = os.path.join(config.BASE_DIR, "uploads")
CHAT_HINT = "검수 입력 (예: 맞아 / 아니 정상이야 / 결함이야 / 저장하지 마 / 왜?)"
IMG_WIDTH = 300          # 원본·heatmap 표시 폭 (스크롤 없이 한 화면에 들어오도록)
CHART_HEIGHT = 140
CHAT_HEIGHT = 470


@st.cache_resource(show_spinner="WinCLIP 모델과 메모리를 불러오는 중…")
def get_engine() -> Engine:
    return Engine()


def _init_state():
    ss = st.session_state
    ss.setdefault("wc_chat", [])
    ss.setdefault("wc_current", None)
    ss.setdefault("wc_upload_key", 0)   # 바꾸면 업로드 칸이 비워짐
    ss.setdefault("wc_last_upload", None)


def _say(text: str):
    st.session_state.wc_chat.append({"role": "assistant", "content": text})


def _clear_uploader():
    st.session_state.wc_upload_key += 1
    st.session_state.wc_last_upload = None


def mix_text(lam: float, active: bool) -> str:
    return f"검수 사례 {1 - lam:.0%} · CLIP {lam:.0%}" if active else "CLIP 100% (zero-shot)"


# ---------------- 판정 / 메시지 ----------------
def _verdict_text(ins: Inspection, status: dict) -> str:
    icon, word = ("🔴", "결함") if ins.is_defect else ("🟢", "정상")
    if ins.active:
        basis = (f"정상 {status['n_normal']}장 · 결함 {status['n_defect']}장의 검수 사례와 비교했습니다 "
                 f"(판정 비중: {mix_text(ins.lam, True)}).")
    else:
        basis = f"검수된 정상 이미지가 {config.N_MIN}장 미만이라 WinCLIP zero-shot으로 판정했습니다."
    lines = [f"{icon} **{word}**으로 판정했습니다. (점수 {ins.score:.2f} / 기준 {ins.threshold:.2f})",
             f"- 가장 의심되는 위치: **{ins.info['peak_region']}**", f"- {basis}"]
    if ins.info.get("in_memory"):
        lines.append("- 이 이미지는 이미 메모리에 있어 저장하지 않습니다. 다른 이미지를 올려 주세요.")
    else:
        lines.append("맞나요? (맞아 / 아니 정상이야 / 결함이야 / 저장하지 마)")
    return "\n".join(lines)


def _explain_text(ins: Inspection) -> str:
    gap = ins.score - ins.threshold
    side = "높아서 결함" if gap > 0 else "낮아서 정상"
    lines = [f"- 점수 {ins.score:.2f}가 기준 {ins.threshold:.2f}보다 {abs(gap):.2f} {side}으로 판정했습니다.",
             f"- heatmap에서 가장 진한 곳은 **{ins.info['peak_region']}**입니다."]
    if ins.active:
        lines.append(f"- 점수는 검수 사례와의 비교 {1 - ins.lam:.0%}와 CLIP의 text 판단 {ins.lam:.0%}를 섞은 값입니다. "
                     "검수 사례 중 비슷한 정상 조각이 없을수록, 결함 조각과 닮을수록 높아집니다.")
    else:
        lines.append("- 아직 검수 사례가 적어 CLIP이 '정상/결함 사진' 문장과 비교한 결과만 사용했습니다.")
    lines.append("검수 결과를 알려주세요. (맞아 / 아니 정상이야 / 결함이야 / 저장하지 마)")
    return "\n".join(lines)


def _review_text(ins: Inspection, label: bool, r: dict, was_active: bool) -> str:
    if not r["ok"]:
        return r["message"]
    word = "결함" if label else "정상"
    agree = "판정과 일치" if label == ins.is_defect else "판정과 다름 → 반대 DB에 저장"
    lines = [f"✅ **{word}**으로 저장했습니다. ({agree})",
             f"- 기준(threshold): {r['before']:.2f} → **{r['after']:.2f}**",
             f"- 메모리: 정상 {r['n_normal']}장 · 결함 {r['n_defect']}장"]
    if label and r.get("windows") is not None:
        n = sum(r["windows"].values())
        lines.append(f"- 결함 의심 조각 {n}개를 결함 DB에 저장했습니다." if n else
                     "- 정상과 충분히 다른 조각이 없어 결함 조각은 저장하지 않았습니다(기록만).")
    if r["active"] and not was_active:
        lines.append(f"- 검수된 정상이 {config.N_MIN}장이 되어 **적응 모드**로 전환했습니다.")
    lines.append("다음 이미지를 올려 주세요.")
    return "\n".join(lines)


def inspect_file(engine: Engine, path: str, name: str):
    """업로드된 파일 1장 판정 → 현재 이미지로 설정하고 채팅에 판정 메시지."""
    ins = engine.inspect(path)
    st.session_state.wc_current = ins
    _say(f"📤 `{name}`\n\n" + _verdict_text(ins, engine.status()))


def _handle_chat(engine: Engine, text: str):
    ss = st.session_state
    ss.wc_chat.append({"role": "user", "content": text})
    ins: Inspection = ss.wc_current
    pending = ins is not None and not ins.reviewed and not ins.info.get("in_memory")
    action, label = parse(text, ins.is_defect if pending else None)
    if not pending:
        _say("지금 검수할 이미지가 없습니다. 왼쪽에서 이미지를 올려 주세요.")
    elif action == "explain":
        _say(_explain_text(ins))
    elif action == "skip":
        engine.apply_review(ins, None)
        _clear_uploader()
        _say("저장하지 않고 넘어갑니다. 다음 이미지를 올려 주세요.")
    elif action == "store":
        was_active = engine.status()["active"]
        r = engine.apply_review(ins, label)
        _clear_uploader()
        _say(_review_text(ins, label, r, was_active))
    else:
        _say("어떻게 처리할지 모르겠어요. **맞아** / **아니 정상이야** / **결함이야** / **저장하지 마** 중에서 알려주세요.")


# ---------------- 화면 ----------------
def _controls(engine: Engine):
    ss = st.session_state
    c1, c2, c3 = st.columns([3.4, 1, 1], vertical_alignment="center")
    with c1:
        up = st.file_uploader("검사할 이미지 업로드", type=["png", "jpg", "jpeg", "bmp"],
                              label_visibility="collapsed", key=f"wc_upload_{ss.wc_upload_key}")
        if up is not None and ss.wc_last_upload != (up.name, up.size):
            ss.wc_last_upload = (up.name, up.size)
            prev = ss.wc_current
            if prev is not None and not prev.reviewed and not prev.info.get("in_memory"):
                _say("이전 이미지는 검수하지 않고 넘어갑니다.")
            os.makedirs(UPLOAD_DIR, exist_ok=True)
            path = os.path.join(UPLOAD_DIR, f"{time.strftime('%Y%m%d_%H%M%S')}_{up.name}")
            with open(path, "wb") as f:
                f.write(up.getbuffer())
            inspect_file(engine, path, up.name)
    with c2:
        if st.button("↺ 초기 상태로", use_container_width=True, help="미리 채운 메모리(정상 30 · 결함 3)로 되돌립니다"):
            engine.reset("seed")
            ss.wc_current = None
            _clear_uploader()
            _say("메모리를 초기 상태(정상 30장 · 결함 3장 검수됨)로 되돌렸습니다.")
    with c3:
        if st.button("⌫ 완전 초기화", use_container_width=True, help="빈 메모리에서 zero-shot부터 시작합니다"):
            engine.reset("empty")
            ss.wc_current = None
            _clear_uploader()
            _say(f"메모리를 비웠습니다. 검수된 정상이 {config.N_MIN}장 모일 때까지 zero-shot으로 판정합니다.")


def _left_panel(engine: Engine):
    ins: Inspection = st.session_state.wc_current
    status = engine.status()
    if ins is None:
        st.info("위에서 이미지를 올리면 판정을 시작합니다.")
    else:
        a, b = st.columns(2)
        with a:
            st.image(ins.image_path, caption="원본", width=IMG_WIDTH)
        with b:
            st.image(engine.overlay(ins.image_path, ins.patch_map), caption="heatmap (진할수록 이상)",
                     width=IMG_WIDTH)
    m = st.columns([1, 1, 1, 1.6])
    if ins is not None:
        m[0].metric("판정", ("🔴 결함" if ins.is_defect else "🟢 정상") + (" · 검수 완료" if ins.reviewed else ""))
        m[1].metric("점수", f"{ins.score:.2f}", f"{ins.score - ins.threshold:+.2f} (기준 대비)", delta_color="inverse")
    m[2].metric("기준 (threshold)", f"{status['threshold']:.2f}")
    m[3].metric("메모리", f"정상 {status['n_normal']} · 결함 {status['n_defect']}",
                mix_text(status["lam"], status["active"]), delta_color="off",
                help="판정 점수에서 검수 사례와의 비교와 CLIP text 판단이 차지하는 비중")
    hist = status["history"]
    if len(hist) >= 2:
        df = pd.DataFrame({"검수 누적 이미지 수": [h["n_normal"] + h["n_defect"] for h in hist],
                           "threshold": [h["threshold"] for h in hist]}).drop_duplicates("검수 누적 이미지 수", keep="last")
        st.caption("검수 누적에 따른 threshold 변화")
        st.line_chart(df, x="검수 누적 이미지 수", y="threshold", height=CHART_HEIGHT)


def _chat_panel(engine: Engine):
    box = st.container(height=CHAT_HEIGHT)
    with box:
        if not st.session_state.wc_chat:
            with st.chat_message("assistant"):
                st.markdown("capsules 이미지를 올리면 판정하고, 채팅으로 받은 검수 결과로 기준을 조정합니다.")
        for msg in st.session_state.wc_chat[-40:]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
    text = st.chat_input(CHAT_HINT, key="wc_chat_input")
    if text:
        _handle_chat(engine, text)
        st.rerun()


def render():
    _init_state()
    st.markdown("##### 🧪 적응형 검사 (WinCLIP · VisA capsules)")
    engine = get_engine()
    _controls(engine)
    left, right = st.columns([1.25, 1])
    with left:
        _left_panel(engine)
    with right:
        _chat_panel(engine)
