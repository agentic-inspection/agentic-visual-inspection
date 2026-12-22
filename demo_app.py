"""1216 portfolio UI. The live application uses stapp_1216.py."""
import os
from datetime import datetime
from types import SimpleNamespace
from uuid import uuid4

import streamlit as st
from PIL import Image

import ui_components as ui
from demo_runtime import ROOT, DEFAULT_MODEL, Gemini, analyze, load_case, replay

st.set_page_config(page_title="VISA + DS-MVTec Adaptive Learning", layout="wide")
st.markdown("""<style>
.stChatMessage p, .stChatMessage div, .stChatMessage span {font-size:18px!important;line-height:1.55}
.stChatInput textarea {font-size:18px!important;line-height:1.45}
.main p {font-size:17px}
</style>""", unsafe_allow_html=True)

ss = st.session_state
ASSETS = ROOT / "assets"
EXPERTS = {"quality": ("품질 검사", "📏"), "cause": ("원인 분석", "⚙️"),
           "history": ("조치 이력", "📜"), "guide": ("조치 지침", "🛠️")}
INTRO = ("VISA + DS-MVTec 멀티클래스 적응학습 데모.\n\n"
         "- 샘플을 선택하고 ‘결함 있나요?’ 또는 ‘결함 위치 보여줘’를 입력하세요.\n"
         "- WinCLIP 검사에서 적응형을 선택하면 검수 과정을 체험할 수 있습니다.")


class SessionHistory:
    """Use the live sidebar contract without sharing chats between visitors."""
    def __init__(self):
        self.chats = {}

    def load_all_chats(self):
        return list(self.chats.values())

    def create_new_chat(self):
        return dict(id=uuid4().hex, title="새로운 대화", createdAt=datetime.now().isoformat(),
                    messages=[dict(role="assistant", content=INTRO)], wc=None, result=None)

    def save_chat(self, chat):
        self.chats[chat["id"]] = chat


def start_chat():
    chat = history.create_new_chat()
    history.save_chat(chat)
    ss.current_chat_id = chat["id"]


def photo(name, caption):
    return dict(path=str(ASSETS / name), caption=caption)


def post(role, content, **kwargs):
    chat["messages"].append(dict(role=role, content=content, **kwargs))
    if role == "user" and len(chat["messages"]) == 2:
        chat["title"] = content[:24]


def show_result(result):
    ui.clear_analysis_panel()
    for step in result["steps"]:
        role = step["role"]
        name, avatar = EXPERTS[role]
        ui.consume_analysis_event(SimpleNamespace(kind="expert", data=dict(
            role=role, name=name, avatar=avatar, text=step["text"], rag_doc=step["source"] or "")))


def capsule(question, segment):
    post("user", question, images=[photo("006.png", "006.JPG · 영상 발췌")])
    if segment:
        post("assistant", "### 이미지 1: 006.JPG\n\ncapsules 결함 위치 · 영상 재생",
             images=[photo("006_mask.png", "Segmentation Mask #1 · 영상 복원"),
                     photo("006_overlay.png", "Overlay Result #1"),
                     photo("006_heat.png", "Anomaly Heatmap #1")],
             dynamic_seg_ctx=dict(origin=str(ASSETS / "006.png"), mask=str(ASSETS / "006_mask.png")))
    else:
        post("assistant", "### 이미지 1: 006.JPG\n\n첨부하신 이미지의 판정 결과는 **불량**입니다.\n\n"
             "- 판정 점수: 31.9059\n- 임계값(95.0%): 22.9346\n\n"
             "record_1.mp4 기록 · ‘결함 위치 보여줘’로 분할 결과를 확인하세요.")


def winclip_panel():
    state = chat["wc"]
    st.markdown("### 🧪 " + ("적응형 검사" if adaptive else "일반 검사"))
    st.caption("WinCLIP · 스크린샷 재생 · 모델과 DB는 변경되지 않습니다.")
    with st.container(height=530):
        if state == "review":
            st.markdown("**🔍 결함 위치 확인** · 기록된 2번 영역을 선택하세요.")
            with Image.open(ROOT / "Winclip_3.png") as image:
                st.image(image.crop((970, 262, 1348, 610)), width=378)
            selected = [i for i, col in enumerate(st.columns(6), 1)
                        if col.checkbox(f"{i}번", key=f"roi_{chat['id']}_{i}")]
            if st.button("선택한 영역으로 저장", type="primary", disabled=selected != [2]):
                chat["wc"] = "saved"
                post("assistant", "✅ **검수 기록 재생** · 2번 영역을 선택한 사례입니다.\n\n"
                     "- 기준: 1.90 → 1.91\n- 메모리: 정상 30장 · 결함 3장 → 4장")
                st.rerun()
            return
        left, right = st.columns(2)
        with Image.open(ROOT / "Winclip_2.png") as image:
            left.image(image.crop((976, 226, 1165, 400)), caption="원본")
            right.image(image.crop((1215, 226, 1404, 400)), caption="heatmap (진할수록 이상)")
        saved = state == "saved"
        left.metric("판정", "🔴 결함")
        right.metric("점수", "4.09")
        left.metric("기준 (threshold)", "1.91" if saved else "1.90")
        right.metric("메모리", "정상 30 · 결함 " + ("4" if saved else "3"))
        if adaptive and not saved and st.button("결함이야 · 위치 검수"):
            review()
        if saved:
            st.caption("검수 후 기록 · 이 대화에만 적용됩니다.")


def review():
    post("user", "결함이야")
    post("assistant", "🔍 **결함 위치를 확인해 주세요.** 오른쪽에서 2번 영역을 선택하세요.")
    chat["wc"] = "review"
    st.rerun()


if "history_manager" not in ss:
    ss.history_manager = SessionHistory()
history = ss.history_manager
if not ss.get("current_chat_id"):
    start_chat()
mode, _ = ui.render_toolbar(demo=True)
ui.render_sidebar(demo=True)
action, cid = ss.pop("pending_action", (None, None))
if action == "delete_chat":
    history.chats.pop(cid, None)
    if cid == ss.current_chat_id:
        start_chat()
    st.rerun()
if action in ("new_chat", "load_chat"):
    ss.current_chat_id = cid
    st.rerun()
chat = history.chats[ss.current_chat_id]
ss.messages = chat["messages"]
adaptive = ss.wc_mode == "adaptive"
wc = ss.wc_mode != "off"
cases = {p.stem: load_case(p) for p in sorted((ROOT / "cases").glob("*.json"))}
with st.sidebar:
    st.markdown("### 데모 설정")
    provider = st.radio("실행 방식", ["Replay", "Hybrid"], horizontal=True)
    hybrid = provider == "Hybrid"
    options = list(cases) if hybrid or wc else ["006", *cases]
    slug = st.selectbox("검사 사례", options, disabled=wc,
                        format_func=lambda k: "캡슐 · 006.JPG" if k == "006" else cases[k]["title"]) if not wc else None
    if hybrid and not wc:
        key = os.getenv("GEMINI_API_KEY") or st.text_input("Gemini API 키", type="password")
        st.caption("분석 버튼을 누르거나 채팅을 보낼 때마다 질문·관찰값·검색 문서가 Google로 전송되며 비용이 발생할 수 있습니다.")
        consent = st.checkbox("전송에 동의하고 분석하기")
    with st.expander("실제 시연 자료"):
        media = st.selectbox("자료", ["선택", *[p.name for p in sorted(ROOT.glob("*.mp4"))],
                                         *[p.name for p in sorted(ROOT.glob("Winclip_*.png"))]])
        if media.endswith(".mp4"):
            st.video(str(ROOT / media))
        elif media.endswith(".png"):
            st.image(str(ROOT / media))
    st.caption("대화는 이 세션에만 남습니다. 비활성화된 기능은 연구 환경 전용입니다.")

if mode != "💬 채팅":
    st.subheader("🚨 실시간 이상탐지")
    st.info("실시간 입력은 연구 환경에서 지원합니다. 여기서는 녹화된 검사 과정을 확인하세요.")
    if (ROOT / "record_1.mp4").exists():
        st.video(str(ROOT / "record_1.mp4"))
    st.stop()

if wc:
    st.caption("Replay · WinCLIP 검수 기록 · 일반은 조회 전용입니다. Hybrid 분석은 WinCLIP을 끄고 실행하세요.")
    run = st.button("WinCLIP 샘플 검사", key="wc_run")
    question = "적응형 검사" if adaptive else "일반 검사"
elif slug == "006":
    st.caption("Replay · 006.JPG · 영상에서 복원한 예시입니다. 새 이미지 추론은 지원하지 않습니다.")
    one, two, three = st.columns([1, 1, 2])
    run = one.button("정상 / 결함 판정", key="classify")
    segment = two.button("결함 위치 보여줘", key="segment")
    three.download_button("샘플 이미지 다운로드", (ASSETS / "006.png").read_bytes(), "006.png", "image/png")
    question = "결함 위치 보여줘" if segment else "첨부한 이미지 정상/결함 판정해줘"
    run = run or segment
else:
    case = cases[slug]
    origin = "합성 예시" if case["origin"] == "synthetic" else "저장된 관찰값"
    st.caption(f"{provider} · {origin} · {case['title']} · {case['question']}")
    question = case["question"]
    run = st.button("Hybrid 분석 실행" if hybrid else "원인 분석 재생", key="analyze",
                    disabled=hybrid and (not key.strip() or not consent))

main, right = st.columns([6.5, 3.5])
ui.render_chat_messages(main, None)
ui.clear_analysis_panel()
if wc and chat["wc"] and (adaptive or chat["wc"] == "inspected"):
    with right:
        winclip_panel()
else:
    if chat["result"] and not wc:
        show_result(chat["result"])
        right.caption("마지막 분석 · " + chat["label"])
    ui.render_troubleshooting_panel(right)
    if chat["result"] and not wc:
        right.download_button("보고서 저장", chat["label"] + "\n" + chat["result"]["report"], "report.txt")

with st.expander("원인 분석에 결함 유형과 실측값을 함께 입력하는 방법"):
    st.caption("데모에서는 왼쪽 검사 사례의 결함 유형과 실측을 사용합니다. "
               "Replay는 정해진 질문을 재생하고 Hybrid는 직접 입력한 질문을 분석합니다.")
    st.code("불량이면 원인과 조치를 알려줘\n결함 유형: cut\n실측: 길이 12 px", language=None)
prompt = st.chat_input("요청을 입력하세요 (예: 결함 위치 보여줘)", accept_file="multiple",
                       file_type=["png","jpg","jpeg"], key="chat_input_main")
if prompt:
    if prompt.files:
        if wc or slug != "006" or len(prompt.files) != 1 or prompt.files[0].getvalue() != (ASSETS/"006.png").read_bytes():
            st.warning("저장된 검사 결과만 재생합니다. 캡슐 사례에서 다운로드한 006.png를 첨부하거나 샘플 버튼을 사용하세요.")
            st.stop()
    question = prompt.text.strip() or question
    run = True

if run:
    if wc:
        if adaptive and chat["wc"] == "inspected" and question in ("결함이야", "맞아", "결함"):
            review()
        if prompt and not any(w in question.lower() for w in ("검사", "winclip", "판정")):
            st.info("‘검사해줘’로 시작한 뒤 적응형 검사에서 ‘결함이야’를 입력하세요.")
            st.stop()
        post("user", question, images=[photo("wc_sample.png", "검사 이미지 · 화면 발췌")])
        post("assistant", "🧪 **WinCLIP 검사 · 기록 재생**\n\n🔴 **결함**으로 판정했습니다. "
             "(점수 4.09 / 기준 1.90)\n\n- 가장 의심되는 위치: 중앙 가운데")
        chat["wc"] = "inspected"
    elif slug == "006":
        segment = any(w in question.lower() for w in ("위치", "분할", "마스크", "영역", "seg", "히트맵"))
        if any(w in question for w in ("원인", "조치")) or not segment and not any(w in question for w in ("판정", "정상", "결함", "불량", "검사")):
            st.info("캡슐은 판정과 위치 재생을 지원합니다. 원인 분석은 왼쪽에서 헤이즐넛 사례를 선택하세요.")
            st.stop()
        capsule(question, segment)
        chat["result"] = None
    else:
        if hybrid:
            if not key.strip() or not consent:
                st.warning("왼쪽에서 API 키와 전송 동의를 확인하세요.")
                st.stop()
            status = right.empty()
            status.info("근거 검색 및 분석 중…")
            try:
                model = Gemini(key, os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
                result = analyze(case, question, model, os.getenv("DEMO_CHROMA_DIR"),
                                 lambda role: status.info(EXPERTS[role][0] + " 완료"))
            except Exception as exc:
                st.error(str(exc) if str(exc).startswith(("Gemini ", "질문만 입력")) else
                         "분석에 실패했습니다. 모델 및 검색 설정을 확인하세요.")
                st.stop()
            finally:
                status.empty()
        else:
            if question != case["question"]:
                st.info("Replay에서는 ‘원인 분석 재생’으로 저장된 질문을 사용하세요. 자유 질문은 Hybrid에서 지원합니다.")
                st.stop()
            try:
                result = replay(case)
            except ValueError as exc:
                st.warning(str(exc))
                st.stop()
        label = f"{provider} · {origin} · {case['title']}"
        images = []
        for field in ("image", "mask", "heatmap"):
            if case.get(field):
                path = (ASSETS / case[field]).resolve()
                if path.is_relative_to(ASSETS.resolve()) and path.is_file() and path.suffix.lower() in {".png",".jpg",".jpeg"}:
                    images.append(photo(case[field], field))
        post("user", question, images=images)
        post("assistant", label + "\n\n" + result["report"])
        chat.update(result=result, label=label)
    st.rerun()
