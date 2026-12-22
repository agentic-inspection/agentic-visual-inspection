"""Streamlit 화면 동작 검증 (AppTest, 임시 메모리 폴더). 실행: python test_wc_view.py

AppTest는 파일 업로드 위젯을 직접 조작할 수 없어서, 테스트용 페이지가
session_state["wc_test_upload"] 경로를 업로드된 파일처럼 판정하게 한다 (inspect_file 사용).
"""
from __future__ import annotations

# Keep legacy flat WinCLIP imports working after moving this manual check.
from pathlib import Path
import sys
WINCLIP_DIR = Path(__file__).resolve().parents[2] / "winclip_adapt"
sys.path.insert(0, str(WINCLIP_DIR))

import json
import os
import shutil
import tempfile

tmp = tempfile.mkdtemp()
os.environ["WINCLIP_MEMORY_DIR"] = os.path.join(tmp, "memory")

from streamlit.testing.v1 import AppTest  # noqa: E402

HERE = str(WINCLIP_DIR)
SCRIPT = os.path.join(tmp, "page.py")
with open(SCRIPT, "w") as f:
    f.write(f"""import os, sys
sys.path.append({HERE!r})
import streamlit as st
import winclip_view as v
v._init_state()
p = st.session_state.pop("wc_test_upload", None)
if p:
    v.inspect_file(v.get_engine(), p, os.path.basename(p))
v.render()
""")
with open(os.path.join(HERE, "memory_seed", "demo_pool.json")) as f:
    POOL = json.load(f)
GOOD = [p for p in POOL if p["label"] == 0]
BAD = [p for p in POOL if p["label"] == 1]

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


def last(at):
    return at.session_state["wc_chat"][-1]["content"]


def metric(at, label):
    return {m.label: m.value for m in at.metric}.get(label)


def upload(at, item):
    at.session_state["wc_test_upload"] = item["path"]
    return at.run()


try:
    at = AppTest.from_file(SCRIPT, default_timeout=120).run()
    check("1 화면 로드 (에러 없음)", not at.exception, str(at.exception) if at.exception else "")
    labels = [m.label for m in at.metric]
    check("2 정답 표시 / 다음 이미지 없음", not at.toggle and all("다음" not in b.label for b in at.button)
          and [b.label for b in at.button] == ["↺ 초기 상태로", "⌫ 완전 초기화"], str([b.label for b in at.button]))
    check("3 메모리 지표 = 미리 채운 상태 + 판정 비중 표시", metric(at, "메모리") == "정상 30 · 결함 3"
          and "검수 사례 77% · CLIP 23%" in str([m.delta for m in at.metric]), f"{labels}")

    key0 = at.session_state["wc_upload_key"]
    upload(at, GOOD[0])
    check("4 업로드 → 판정 메시지", "판정했습니다" in last(at) and not at.exception, last(at).split("\n")[1])
    at.chat_input[0].set_value("왜?").run()
    check("5 '왜?' → 설명, 업로드 칸 유지", "기준" in last(at) and at.session_state["wc_upload_key"] == key0)
    at.chat_input[0].set_value("정상이야").run()
    check("6 검수 → 저장 + 업로드 칸 비워짐", "저장했습니다" in last(at) and metric(at, "메모리") == "정상 31 · 결함 3"
          and at.session_state["wc_upload_key"] == key0 + 1 and "다음 이미지를 올려" in last(at))
    at.chat_input[0].set_value("맞아").run()
    check("7 검수 후 '맞아' → 업로드 안내", "이미지를 올려 주세요" in last(at))

    upload(at, BAD[0])
    at.chat_input[0].set_value("결함이야").run()
    check("8 결함 검수 → 결함 DB 증가", metric(at, "메모리") == "정상 31 · 결함 4", metric(at, "메모리"))

    upload(at, GOOD[1])
    at.chat_input[0].set_value("다음").run()
    check("9 '다음'은 이제 명령 아님 → 되묻기", "모르겠어요" in last(at))
    at.chat_input[0].set_value("저장하지 마").run()
    check("10 저장 안 함 → DB 변화 없음 + 업로드 칸 비워짐", "저장하지 않고" in last(at)
          and metric(at, "메모리") == "정상 31 · 결함 4" and at.session_state["wc_upload_key"] == key0 + 3)

    upload(at, GOOD[0])
    check("11 이미 저장한 이미지 다시 올림 → 저장 안 함 안내", "이미 메모리에 있어" in last(at))

    at.button[1].click().run()  # ⌫ 완전 초기화
    check("12 완전 초기화", metric(at, "메모리") == "정상 0 · 결함 0"
          and "zero-shot" in str([m.delta for m in at.metric]))
    at.button[0].click().run()  # ↺ 초기 상태로
    check("13 초기 상태로", metric(at, "메모리") == "정상 30 · 결함 3")
    check("14 실행 중 예외 없음", not at.exception, str(at.exception) if at.exception else "")
finally:
    shutil.rmtree(tmp)

print(f"\n총 {len(RESULTS)}개 중 통과 {sum(RESULTS)}, 실패 {len(RESULTS) - sum(RESULTS)}")
raise SystemExit(0 if all(RESULTS) else 1)
