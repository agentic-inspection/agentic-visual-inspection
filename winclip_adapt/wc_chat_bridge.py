"""채팅 페이지 ↔ WinCLIP 검사 연결 (1116: VisA 12개 카테고리 · 일반/적응형 모드 · segmentation).

모드 (상단 'WinCLIP 검사' 선택: 끔 / 일반 / 적응형, 꺼져 있어도 "적응형 검사해줘" · "winclip 검사해줘"로 실행)
- 일반  : train 정상 전부로 만든 메모리를 읽기만 함. 판정 → "결함 위치 보여줘"에서 segmentation
- 적응형: seed(정상 30 · 결함 3)에서 시작한 카테고리별 메모리. 판정과 segmentation을 함께 보여 주고, 검수로 DB·기준 갱신
카테고리: CLIP prototype 분류기(wc_category). unknown(최고 코사인 < 기준)이면 패널에서 사용자가 고름
segmentation (1206): 카테고리별 GT 학습 모델(wc_gtseg)은 2026-12-07부터 꺼 둠 (_gtseg_on). 지금은 '히트맵 기준'만 사용
- GT 학습 모델: 판정 때 계산한 patch feature·히트맵 3장 + 원본(448) → 결함 확률, 확률 기준 슬라이더
- 히트맵 기준(기존): 판정 때 계산한 히트맵(Inspection.patch_map)을 그대로 씀 (재채점 없음)
- 기본 픽셀 기준 = 메모리의 정상 이미지(자기 빼고) 히트맵 최고점의 95% 지점, 적응형은 정상이 쌓일 때마다 갱신
- 슬라이더 2개(투명도, 픽셀 기준)는 화면만 바꿈. DB·저장된 기준은 그대로
적응형 판정 → 분할 → 검수 연결 (1206)
- 판정 메시지에 분할 결과를 함께 안내: 결함+위치 / 결함인데 위치 못 찾음 / 정상인데 의심 영역 / 정상+깨끗(분할은 접어 둠, 버튼으로 보기)
- '결함이야' 후 분할이 위치를 찾았으면 저장 탭 맨 앞에 '🗺️ 분할 결과': [이 위치로 저장] 또는 채팅 "맞아"
  → 분할 마스크를 색칠 마스크처럼 저장 (save_defect 방식 4, 색칠과 같은 규칙). 🅰 모델 박스 · 🅱 색칠은 그대로 유지
- 🅱 색칠 캔버스 배경에 분할 결과 테두리 표시, '분할 결과 + 칠한 영역'으로 합쳐서 저장 가능

stapp에서 쓰는 함수
- wants_inspect(text, has_images) / inspect(path, name, text) / try_text(text) / abandon() / render_panel(post)
결함 DB 저장 (기능 2, 결함으로 검수하면 우측 패널 상단 탭): A 모델 박스 (1 자동 / 2 후보 상자, 채팅 "1, 3번" · "없음" · "자동")
· B 색칠 (3, 칸 면적 10% 이상 칠해진 칸에 닿는 조각 중 히트맵 상위 10개). 기록은 wc_inspector.save_defect 참고
"""
from __future__ import annotations

import os
import re
from typing import Callable, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from PIL import ImageDraw, ImageFont

import wc_canvas
import wc_gtseg as gtseg
import wc_config as config
import wc_registry as reg
import winclip_view as view
from wc_engine import Inspection
from wc_inspector import Inspector
from wc_data import load_image
from wc_review import parse

ADAPTIVE_WORDS = ("적응형",)
GENERAL_WORDS = ("winclip", "윈클립", "일반 검사", "일반검사")
SEG_WORDS = ("위치", "어디", "영역", "segmentation", "세그", "마스크")
MODE_NAMES = {"general": "일반", "adaptive": "적응형"}
PANEL_IMG_WIDTH = 210
SEG_IMG_WIDTH = 2 * PANEL_IMG_WIDTH
CHECK_IMG_WIDTH = 2 * PANEL_IMG_WIDTH
STORE_TABS = ["🅰 모델 박스", "🅱 색칠"]
SEG_STORE_TAB = "🗺️ 분할 결과"   # 1206: 분할 모델 마스크를 확인받아 저장 (모델이 위치를 찾았을 때만 맨 앞에)
CONFIRM_WORDS = ("맞아", "맞습니다", "그대로", "좋아", "이 위치", "저장해")
CONFIRM_EXACT = ("응", "ㅇㅇ", "ㅇ", "네", "예", "ok", "오케이")
PAINT_MODES = ["칠한 영역만", "분할 결과 + 칠한 영역"]
CANVAS_WIDTH = 360  # 색칠 캔버스는 폭이 고정이라 패널(약 370px)보다 좁게
N_CANDIDATES = 6
BOX = 1
NONE_WORDS = ("없음", "없어", "아무것도", "해당 없", "전부 아니", "다 아니")
AUTO_WORDS = ("자동",)


@st.cache_resource(show_spinner="WinCLIP 모델을 불러오는 중…")
def inspector() -> Inspector:
    return Inspector()


def _ss():
    ss = st.session_state
    ss.setdefault("wc_current", None)       # 마지막 판정 (Inspection)
    ss.setdefault("wc_engine_loaded", False)
    ss.setdefault("wc_check", None)         # 결함 위치 체크 대기: {"cands": [(r, c), ...]}
    ss.setdefault("wc_need_cat", None)      # 카테고리 unknown: {"path", "name", "mode", "pred"}
    ss.setdefault("wc_seg_on", set())       # segmentation을 보여 줄 image_id (일반: 요청 후, 적응형: 바로)
    ss.setdefault("wc_ctx", False)          # 마지막 이미지 분석이 WinCLIP이었는지 ("결함 위치 보여줘" 라우팅용)
    ss.setdefault("wc_mode", "off")         # 상단 선택 (off / general / adaptive)
    return ss


# ---------------- 라우팅 ----------------
def _resolve_mode(text: str) -> Optional[str]:
    t = (text or "").lower()
    if any(w in t for w in ADAPTIVE_WORDS):
        return "adaptive"
    mode = _ss().wc_mode
    if mode in ("general", "adaptive"):
        return mode
    if any(w in t for w in GENERAL_WORDS):
        return "general"
    return None


def wants_inspect(text: str, has_images: bool) -> bool:
    return has_images and _resolve_mode(text) is not None


def pending() -> Optional[Inspection]:
    """적응형 검사에서 검수를 기다리는 이미지."""
    ins = _ss().wc_current
    if ins is not None and ins.mode == "adaptive" and not ins.reviewed and not ins.info.get("in_memory"):
        return ins
    return None


def inspect(path: str, name: str, text: str = "") -> str:
    ss = _ss()
    mode = _resolve_mode(text) or "general"
    insp = inspector()
    ss.wc_engine_loaded, ss.wc_ctx = True, True
    ss.right_panel_view = "adaptive"
    note = "이전 이미지는 검수하지 않고 넘어갑니다.\n\n" if pending() is not None else ""
    if pending() is not None:
        ss.wc_current.reviewed = True
    pred = insp.classify(path)
    if pred["category"] is None:
        ss.wc_need_cat = {"path": path, "name": name, "mode": mode, "pred": pred}
        ss.wc_current, ss.wc_check = None, None
        top = ", ".join(f"{c} {v:.2f}" for c, v in pred["ranked"][:3])
        return (f"🧪 **WinCLIP {MODE_NAMES[mode]} 검사** · `{name}`\n\n{note}"
                f"❓ 제품 카테고리를 확실히 알 수 없습니다 (가장 가까운 후보: {top} / 기준 {pred['threshold']:.2f}).\n"
                "- 오른쪽 패널에서 카테고리를 골라 주세요. 채팅으로 \"pcb2\"처럼 이름을 적어도 됩니다.")
    return note + _run(path, name, pred["category"], mode, pred)


def _run(path: str, name: str, cat: str, mode: str, pred: Optional[dict]) -> str:
    ss = _ss()
    insp = inspector()
    with st.spinner(f"{cat} 메모리로 판정 중…"):
        ins = insp.inspect(path, cat, mode, classification=pred)
    ss.wc_current, ss.wc_check, ss.wc_need_cat = ins, None, None
    if mode == "adaptive":
        info = _seg_info(ins)
        if info is not None and not ins.is_defect and not info["regions"]:
            ss.wc_seg_on.discard(ins.image_id)   # 정상 판정 + 분할도 깨끗: 분할은 접어 둠 (버튼으로 보기)
        else:
            ss.wc_seg_on.add(ins.image_id)
    else:
        ss.wc_seg_on.discard(ins.image_id)
    how = (f"분류기 {pred['cos']:.2f}" if pred and pred.get("category") == cat else "사용자 선택")
    head = f"🧪 **WinCLIP {MODE_NAMES[mode]} 검사** · `{name}` · 카테고리 **{cat}** ({how})\n\n"
    return head + _verdict_text(ins, insp.status(cat, mode))


def _verdict_text(ins: Inspection, status: dict) -> str:
    if ins.mode == "adaptive":
        return view._verdict_text(ins, status) + "\n\n" + _seg_line(ins)
    icon, word = ("🔴", "결함") if ins.is_defect else ("🟢", "정상")
    return "\n".join([
        f"{icon} **{word}**으로 판정했습니다. (점수 {ins.score:.2f} / 기준 {ins.threshold:.2f})",
        f"- 가장 의심되는 위치: **{ins.info['peak_region']}**",
        f"- train 정상 {status['n_normal']}장과 비교했습니다 (일반 검사: 메모리를 바꾸지 않음).",
        "결함 영역을 보려면 \"**결함 위치 보여줘**\"라고 입력하세요."])


def choose_category(cat: str) -> str:
    """unknown이었던 이미지(또는 지금 이미지)를 고른 카테고리로 다시 판정."""
    ss = _ss()
    if ss.wc_need_cat is not None:
        n = ss.wc_need_cat
        return _run(n["path"], n["name"], cat, n["mode"], n["pred"])
    ins = ss.wc_current
    return _run(ins.image_path, ins.image_path.split("/")[-1], cat, ins.mode, ins.info.get("classification"))


def _pct(a: float) -> str:
    return f"{a:.1f}%" if a >= 0.1 else "<0.1%"


def _seg_reply(ins: Inspection) -> str:
    ss = _ss()
    ss.wc_seg_on.add(ins.image_id)
    ss.right_panel_view = "adaptive"
    if _gtseg_on(ins):
        _, info = gtseg.segment(ins, width=SEG_IMG_WIDTH)
        lines = [f"🗺️ **결함 위치**를 오른쪽 패널에 표시했습니다. ({ins.category} GT 학습 분할 모델, 확률 기준 {info['t']:.2f})"]
    else:
        thr = _default_pixel_thr(ins)
        _, info = Inspector.segment(ins.image_path, ins.patch_map, thr, width=SEG_IMG_WIDTH)
        lines = [f"🗺️ **결함 위치**를 오른쪽 패널에 표시했습니다. (히트맵 재사용, 픽셀 기준 {thr:.2f})"]
    if info["regions"]:
        top = ", ".join(f"{pos} ({_pct(a)})" for a, pos in info["regions"][:3])
        lines.append(f"- 기준을 넘는 영역 {len(info['regions'])}곳, 이미지의 {info['area_pct']:.1f}%: {top}")
    else:
        lines.append("- 기준을 넘는 영역이 없습니다. 패널의 슬라이더로 기준을 낮춰 볼 수 있습니다.")
    lines.append("- 슬라이더는 화면만 바꾸고 저장된 기준은 그대로입니다.")
    return "\n".join(lines)


# ---------------- 판정 → 분할 연결 (1206) ----------------
def _gtseg_on(ins: Inspection) -> bool:
    """GT 학습 분할 모델 사용 여부. 2026-12-07: 앱에서 꺼 둠 (원문 지표 비교 후 결정, 분할은 '히트맵 기준'만).
    다시 쓰려면 아래 return False를 지우고 그 다음 줄 주석을 풀면 됨 (분할 결과 탭·색칠 배경 테두리도 함께 살아남)."""
    return False
    # return gtseg.available(ins)


def _seg_key(ins: Inspection) -> str:
    return ins.image_id + ins.category + ins.mode


def _seg_t(ins: Inspection) -> float:
    """분할 확률 기준: 패널 슬라이더로 바꿨으면 그 값, 아니면 모델 기본값."""
    v = st.session_state.get(f"wc_gtseg_t_{_seg_key(ins)}")
    return float(v) if v is not None else float(gtseg.defaults(ins.category)["t"])


def _seg_info(ins: Inspection) -> Optional[dict]:
    """GT 분할 모델 결과 요약 (기본 확률 기준). 모델을 쓸 수 없으면 None (기존 히트맵 방식)."""
    if not _gtseg_on(ins):
        return None
    if "gtseg_info" not in ins.info:
        ins.info["gtseg_info"] = gtseg.segment(ins, width=SEG_IMG_WIDTH)[1]
    return ins.info["gtseg_info"]


def _seg_line(ins: Inspection) -> str:
    """판정과 분할 결과를 함께 본 안내 (결함+위치 / 결함+위치 없음 / 정상+의심 영역 / 정상+깨끗)."""
    info = _seg_info(ins)
    if info is None:
        return "🗺️ 결함 위치(segmentation)는 오른쪽 패널에 함께 표시했습니다. (히트맵 기준)"
    regs = info["regions"]
    top = ", ".join(f"{pos} ({_pct(a)})" for a, pos in regs[:3])
    if ins.is_defect and regs:
        return (f"🗺️ **결함 위치**: {len(regs)}곳, 이미지의 {info['area_pct']:.1f}% — {top}. 오른쪽 패널에 표시했습니다.\n"
                "- 결함이 맞으면 다음 단계에서 이 위치를 그대로 결함 DB에 저장할 수 있습니다.")
    if ins.is_defect:
        return (f"🗺️ 결함으로 판정했지만 분할 모델이 위치를 특정하지 못했습니다. "
                f"히트맵에서 가장 의심되는 곳: **{ins.info['peak_region']}** (패널에서 '히트맵 기준'으로 볼 수 있습니다).")
    if regs:
        return (f"⚠️ 정상으로 판정했지만 분할 모델이 의심 영역 {len(regs)}곳을 찾았습니다: {top}. "
                "오른쪽 패널에서 확인해 주세요.")
    return "🗺️ 분할 모델도 결함 영역을 찾지 않았습니다. 위치를 보려면 패널의 [결함 위치 보기]를 누르세요."


def _seg_mask_ok(ins: Inspection) -> bool:
    return _seg_info(ins) is not None and bool(gtseg.mask_full(ins, _seg_t(ins)).any())


def save_seg() -> str:
    """분할 결과 탭: 분할 모델 마스크(지금 확률 기준)를 색칠 마스크처럼 저장 (방식 4)."""
    ss = _ss()
    ins: Inspection = ss.wc_current
    insp = inspector()
    t = _seg_t(ins)
    mask = gtseg.mask_full(ins, t)
    ss.wc_check = None
    was_active = insp.status(ins.category, "adaptive")["active"]
    r = insp.save_defect(ins, 4, paint_mask=mask,
                         extra={"seg_t": t, "seg_variant": gtseg.defaults(ins.category)["variant"]})
    e = r.get("log", {})
    head = (f"🗺️ 분할 결과 위치(이미지의 {e.get('paint_area_pct', 0):.1f}%, 확률 기준 {t:.2f})를 그대로 써서 "
            f"결함 칸 {len(e.get('defect_cells', []))}개에서 결함 조각을 저장했습니다.\n\n")
    return _store_text(ins, r, was_active, head)


def try_text(text: str) -> Optional[str]:
    """채팅 문장 처리: 카테고리 선택 → 위치 보여줘 → (적응형) 검수. 해당 없으면 None (에이전트로 넘김)."""
    ss = _ss()
    t = (text or "").strip().lower()
    if not t:
        return None
    if ss.wc_need_cat is not None:
        hit = [c for c in sorted(reg.categories(), key=len, reverse=True) if c in t.replace(" ", "")]
        if hit:
            return choose_category(hit[0])
    ins = ss.wc_current
    if ss.wc_ctx and ins is not None and any(w in t for w in SEG_WORDS):
        return _seg_reply(ins)
    if pending() is not None:
        return try_review(text)
    return None


def try_review(text: str) -> Optional[str]:
    ins = pending()
    if ins is None:
        return None
    insp = inspector()
    st.session_state.right_panel_view = "adaptive"
    if _ss().wc_check is not None:
        reply = _check_by_text(text)
        if reply is not None:
            return reply
    action, label = parse(text, ins.is_defect)
    if action == "explain":
        return view._explain_text(ins)
    if action == "skip":
        insp.apply_review(ins, None)
        return "저장하지 않고 넘어갑니다. 다음 이미지를 올려 주세요."
    if action == "store" and label:
        return _start_check(ins)
    if action == "store":
        was_active = insp.status(ins.category, "adaptive")["active"]
        r = insp.apply_review(ins, label)
        return view._review_text(ins, label, r, was_active) + _pixel_change(r)
    return None


def _pixel_change(r: dict) -> str:
    if r.get("ok") and r.get("pixel_after") is not None and np.isfinite(r.get("pixel_after", np.nan)):
        return f"\n- 픽셀 기준(segmentation): {r['pixel_before']:.3f} → **{r['pixel_after']:.3f}**"
    return ""


def abandon():
    """다른 이미지 분석(에이전트)으로 넘어감: 검수 대기 해제(저장 안 함), 위치 요청도 에이전트로."""
    ss = _ss()
    ins = pending()
    if ins is not None:
        ins.reviewed = True
    ss.wc_check, ss.wc_need_cat, ss.wc_ctx = None, None, False


# ---------------- 결함 DB 저장 (기능 2): 탭 A 모델 박스 (1 자동 / 2 후보 상자) · 탭 B 색칠 (3) ----------------
def candidates(patch_map: np.ndarray, n: int = N_CANDIDATES) -> List[Tuple[int, int]]:
    """heatmap 최고점부터, 이미 고른 영역과 겹치지 않게 n개 (영역 중심 patch 좌표)."""
    pm = patch_map.astype(float).copy()
    g = pm.shape[0]
    out = []
    for _ in range(n):
        r, c = np.unravel_index(int(pm.argmax()), pm.shape)
        if not np.isfinite(pm[r, c]):
            break
        out.append((int(r), int(c)))
        pm[max(r - 2 * BOX, 0):min(r + 2 * BOX + 1, g), max(c - 2 * BOX, 0):min(c + 2 * BOX + 1, g)] = -np.inf
    return out


def _box(rc, g):
    r, c = rc
    return max(r - BOX, 0), max(c - BOX, 0), min(r + BOX, g - 1), min(c + BOX, g - 1)


def numbered_overlay(ins: Inspection, cands, width: int = 420):
    """heatmap 위에 후보 영역 번호 상자."""
    img = Inspector.overlay(ins.image_path, ins.patch_map, width=width)
    g = ins.patch_map.shape[0]
    sx, sy = img.width / g, img.height / g
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(14, width // 22))
    except OSError:
        font = ImageFont.load_default()
    for i, rc in enumerate(cands, start=1):
        r0, c0, r1, c1 = _box(rc, g)
        x0, y0, x1, y1 = c0 * sx, r0 * sy, (c1 + 1) * sx, (r1 + 1) * sy
        d.rectangle([x0, y0, x1, y1], outline=(255, 214, 0), width=3)
        d.rectangle([x0, y0, x0 + font.size * 0.9, y0 + font.size * 1.15], fill=(255, 214, 0))
        d.text((x0 + 3, y0 + 1), str(i), fill=(0, 0, 0), font=font)
    return img


def cells_overlay(path: str, cells: np.ndarray, width: int = 420):
    """색칠로 정해진 결함 칸(15×15)을 노란 상자로."""
    img = Inspector._resized(path, width)
    g = cells.shape[0]
    sx, sy = img.width / g, img.height / g
    d = ImageDraw.Draw(img)
    for r, c in zip(*np.nonzero(cells)):
        d.rectangle([c * sx, r * sy, (c + 1) * sx, (r + 1) * sy], outline=(255, 214, 0), width=2)
    return img


def _start_check(ins: Inspection) -> str:
    ss = _ss()
    ss.wc_check = {"cands": candidates(ins.patch_map), "seg": _seg_mask_ok(ins)}
    n = len(ss.wc_check["cands"])
    seg = ("- 🗺️ 분할 결과: 패널에 표시된 위치가 맞으면 [**이 위치로 저장**] 또는 채팅으로 \"맞아\"\n"
           if ss.wc_check["seg"] else "")
    return (f"🔍 **결함 DB에 어떻게 저장할지 골라 주세요.** 오른쪽 패널 위 탭에서 고를 수 있습니다.\n{seg}"
            f"- 탭 A 모델 박스: [**자동 저장**] (히트맵 상위 조각) 또는 의심 영역 {n}곳 중 실제 결함 번호를 골라 "
            "[**선택한 상자로 저장**]. 채팅으로 \"1, 3번\" / 표시된 곳에 없으면 \"없음\" / \"자동\"도 됩니다.\n"
            "- 탭 B 색칠: 결함 부위를 직접 칠하고 [**칠한 영역으로 저장**] (칠한 마스크는 따로 보관)")


def _check_by_text(text: str) -> Optional[str]:
    t = text.replace(" ", "")
    n = len(_ss().wc_check["cands"])
    if any(w.replace(" ", "") in t for w in NONE_WORDS):
        return save_checked([])
    if any(w in t for w in AUTO_WORDS):
        return save_checked(None)
    if _ss().wc_check.get("seg") and (any(w.replace(" ", "") in t for w in CONFIRM_WORDS)
                                      or t.lower() in CONFIRM_EXACT):
        return save_seg()
    nums = [int(x) for x in re.findall(r"\d+", text)]
    if nums and all(1 <= x <= n for x in nums):
        return save_checked(sorted(set(x - 1 for x in nums)))
    if nums:
        return f"1 ~ {n}번 중에서 골라 주세요."
    return None


def _store_text(ins: Inspection, r: dict, was_active: bool, head: str) -> str:
    if not r.get("ok"):
        return r["message"]
    e = r["log"]
    cnt = e.get("stored_counts", {})
    lines = [head + view._review_text(ins, True, r, was_active) + _pixel_change(r),
             f"- 저장 방식 {r['method']}: {e['method_name']} · 조각 small {cnt.get('small', 0)} / mid {cnt.get('mid', 0)} / "
             f"patch {cnt.get('patch', 0)} · 기록: {ins.category} 적응형 메모리 log.json (원본 사본, 조각 위치 포함)"]
    return "\n".join(lines)


def save_checked(picked: Optional[List[int]]) -> str:
    """탭 A. picked: 실제 결함인 후보 번호(0부터). None이면 (1) 자동 저장, []이면 결함 조각 없이 기록만 (2)."""
    ss = _ss()
    ins: Inspection = ss.wc_current
    insp = inspector()
    cands = ss.wc_check["cands"]
    ss.wc_check = None
    was_active = insp.status(ins.category, "adaptive")["active"]
    if picked is None:
        return _store_text(ins, insp.save_defect(ins, 1), was_active, "")
    g = ins.patch_map.shape[0]
    r = insp.save_defect(ins, 2, boxes=[_box(cands[i], g) for i in picked])
    head = (f"🔍 고른 상자 {', '.join(str(i + 1) for i in picked)}번에서 결함 조각을 저장했습니다.\n\n"
            if picked else "🔍 표시된 영역에 결함이 없다고 하셔서 결함 조각은 저장하지 않았습니다.\n\n")
    return _store_text(ins, r, was_active, head)


def save_painted(mask_disp: np.ndarray, with_seg: bool = False) -> str:
    """탭 B. 화면 크기 마스크 → 원본 해상도로 저장 → 겹침 기준 ①로 결함 칸 → 조각 저장 (3).
    with_seg: 분할 결과 마스크와 합쳐서 저장 (분할이 일부만 잡았을 때 덧칠)."""
    ss = _ss()
    ins: Inspection = ss.wc_current
    insp = inspector()
    ss.wc_check = None
    was_active = insp.status(ins.category, "adaptive")["active"]
    orig = load_image(ins.image_path).size
    mask = wc_canvas.to_original(mask_disp, orig)
    extra = None
    if with_seg:
        t = _seg_t(ins)
        mask = mask | gtseg.mask_full(ins, t)
        extra = {"union_with_seg": True, "seg_t": t}
    r = insp.save_defect(ins, 3, paint_mask=mask, extra=extra)
    e = r.get("log", {})
    head = (f"🖌️ 칠한 영역(이미지의 {e.get('paint_area_pct', 0):.1f}%)에서 결함 칸 {len(e.get('defect_cells', []))}개를 정해 "
            f"결함 조각을 저장했습니다. 칠한 마스크: `{os.path.basename(e.get('paint_mask', ''))}`\n\n")
    return _store_text(ins, r, was_active, head)


def _store_tabs(ins: Inspection, post: Optional[Callable]):
    """우측 패널 상단 탭: A 모델 박스 (1 자동 / 2 후보 상자) · B 색칠 (3)."""
    ss = _ss()
    cands = ss.wc_check["cands"]
    reply = None
    st.markdown("**💾 결함 DB 저장** — 저장 방식을 고르세요")
    # 탭 모양 선택 버튼: st.tabs는 숨은 탭도 미리 그려서, 색칠 캔버스(iframe)가 보이지 않는 상태로 만들어지면 크기를 못 잡음
    #   → 고른 탭만 그림
    tabs = ([SEG_STORE_TAB] if ss.wc_check.get("seg") else []) + STORE_TABS
    tab = st.segmented_control("저장 방식", tabs, default=tabs[0], key=f"wc_store_tab_{ins.image_id}",
                               label_visibility="collapsed") or tabs[0]
    m = None
    if tab == SEG_STORE_TAB:
        t = _seg_t(ins)
        img, info = gtseg.segment(ins, t=t, width=CHECK_IMG_WIDTH)
        st.image(img, width=CHECK_IMG_WIDTH)
        st.caption(f"분할 모델 결과 · 확률 기준 {t:.2f} · 이미지의 {info['area_pct']:.1f}% · 영역 {len(info['regions'])}곳. "
                   f"칠해진 칸(칸 면적 {config.PAINT_CELL_FRACTION:.0%} 이상)에 닿는 조각 중 히트맵 상위 "
                   f"{config.PAINT_TOP_K}개를 저장합니다 (색칠과 같은 규칙).")
        if st.button("이 위치로 저장", type="primary", use_container_width=True, key="wc_seg_save"):
            reply = save_seg()
        st.caption("위치가 틀리면 🅰 모델 박스(자동·후보 상자)나 🅱 색칠 탭에서 고쳐 저장하세요.")
    elif tab == STORE_TABS[0]:
        if st.button("(1) 자동 저장 — 히트맵 상위 조각", use_container_width=True, key="wc_chk_auto",
                     help=f"기존 방식: 수준별 히트맵 상위 {config.DEFECT_TOP_K}개 (정상과 비슷한 조각 제외)"):
            reply = save_checked(None)
        st.caption("(2) 후보 상자 선택 — 실제 결함인 번호를 고르세요 (채팅 \"1, 3번\" / \"없음\"도 가능)")
        st.image(numbered_overlay(ins, cands, width=CHECK_IMG_WIDTH), width=CHECK_IMG_WIDTH)
        cols = st.columns(min(len(cands), 6))
        picked = [i for i in range(len(cands))
                  if cols[i % len(cols)].checkbox(f"{i + 1}번", key=f"wc_chk_{ins.image_id}_{i}")]
        if st.button("선택한 상자로 저장", type="primary", use_container_width=True, key="wc_chk_save",
                     help="아무것도 고르지 않으면 결함 조각 없이 기록만 남깁니다"):
            reply = save_checked(picked)
    else:
        bw = st.slider("붓 굵기", 4, 40, 16, 2, key=f"wc_brush_{ins.image_id}")
        with_seg = False
        if ss.wc_check.get("seg"):
            # 배경에 분할 결과 테두리(빨간 선)를 참고로 표시
            bg = gtseg.segment(ins, t=_seg_t(ins), alpha=0.0, width=CANVAS_WIDTH)[0]
            with_seg = st.radio("저장할 영역", PAINT_MODES, horizontal=True, key=f"wc_paint_mode_{ins.image_id}",
                                help="빨간 테두리 = 분할 모델 결과. 분할이 일부만 잡았으면 '분할 결과 + 칠한 영역'") == PAINT_MODES[1]
        else:
            bg = Inspector._resized(ins.image_path, CANVAS_WIDTH)
        m = wc_canvas.paint(bg, key=f"wc_canvas_{ins.image_id}", stroke_width=bw)
        if m is None:
            st.caption("결함 부위를 칠하세요. 칠한 영역이 칸(15×15) 면적의 "
                       f"{config.PAINT_CELL_FRACTION:.0%} 이상인 칸에 닿는 조각 중 히트맵 상위 {config.PAINT_TOP_K}개를 수준별로 저장합니다.")
        else:
            orig = wc_canvas.to_original(m, load_image(ins.image_path).size)
            cells = Inspector.paint_cells(Inspector.cell_coverage(orig, ins.patch_map.shape[0]))
            st.image(cells_overlay(ins.image_path, cells, width=CHECK_IMG_WIDTH), width=CHECK_IMG_WIDTH)
            st.caption(f"칠한 면적 {100 * m.mean():.1f}% → 결함 칸 {int(cells.sum())}개 (노란 칸, "
                       f"칸 면적 {config.PAINT_CELL_FRACTION:.0%} 이상 칠해진 칸)")
        if st.button("칠한 영역으로 저장", type="primary", use_container_width=True, key="wc_paint_save",
                     disabled=m is None):
            reply = save_painted(m, with_seg)
    if reply is not None:
        if post is not None:
            post("assistant", reply)
        st.rerun()


def _review_buttons(ins: Inspection, post: Optional[Callable]):
    """적응형 검수 대기: 패널에서도 바로 검수 (채팅과 같은 동작)."""
    b = st.columns(3)
    reply, user = None, None
    if b[0].button("🟢 정상으로 저장", use_container_width=True, key=f"wc_rev_ok_{ins.image_id}"):
        insp = inspector()
        was_active = insp.status(ins.category, "adaptive")["active"]
        r = insp.apply_review(ins, False, source="panel")
        user, reply = "정상이야", view._review_text(ins, False, r, was_active) + _pixel_change(r)
    if b[1].button("🔴 결함으로 저장…", use_container_width=True, key=f"wc_rev_bad_{ins.image_id}"):
        user, reply = "결함이야", _start_check(ins)
    if b[2].button("저장 안 함", use_container_width=True, key=f"wc_rev_skip_{ins.image_id}"):
        inspector().apply_review(ins, None)
        user, reply = "저장하지 마", "저장하지 않고 넘어갑니다. 다음 이미지를 올려 주세요."
    if reply is not None:
        if post is not None:
            post("user", user)
            post("assistant", reply)
        st.rerun()


# ---------------- segmentation 패널 ----------------
def _default_pixel_thr(ins: Inspection) -> float:
    """메모리의 기준 (정상 10장 미만이라 기준이 없으면 zero-shot 결함 확률 0.5)."""
    return float(ins.pixel_threshold) if np.isfinite(ins.pixel_threshold) else config.INIT_THRESHOLD


SEG_METHODS = ["GT 학습 모델", "히트맵 기준"]


def _seg_panel(ins: Inspection):
    key = ins.image_id + ins.category + ins.mode
    if _gtseg_on(ins):
        how = st.radio("분할 방식", SEG_METHODS, horizontal=True, key=f"wc_seg_how_{key}",
                       help="GT 학습 모델: GT 마스크로 학습한 카테고리별 분할 모델 (기본). 히트맵 기준: 이상 점수 히트맵을 기준값으로 자름")
        if how == SEG_METHODS[0]:
            _gt_seg_panel(ins, key)
            return
    _heatmap_seg_panel(ins, key)


def _gt_seg_panel(ins: Inspection, key: str):
    d = gtseg.defaults(ins.category)
    c1, c2 = st.columns(2)
    alpha = c1.slider("오버레이 투명도", 0.0, 1.0, 0.45, 0.05, key=f"wc_seg_alpha_{key}")
    t = c2.slider("확률 기준", 0.05, 0.95, float(d["t"]), 0.05, key=f"wc_gtseg_t_{key}",
                  help=f"기본값 {d['t']:.2f} = 학습 때 검증 이미지로 고른 값. 낮추면 더 넓게 칠함. 화면만 바뀜")
    img, info = gtseg.segment(ins, t=t, alpha=alpha, width=SEG_IMG_WIDTH)
    st.image(img, width=SEG_IMG_WIDTH)
    reg_txt = (", ".join(f"{pos} {_pct(a)}" for a, pos in info["regions"][:3]) if info["regions"] else "없음")
    moved = "" if abs(t - d["t"]) < 1e-9 else f" (기본값 {d['t']:.2f}에서 바꿈)"
    st.caption(f"🗺️ GT 학습 모델 · 확률 기준 {t:.2f}{moved} · 마스크 {info['area_pct']:.1f}% · "
               f"영역 {len(info['regions'])}곳: {reg_txt}")


def _heatmap_seg_panel(ins: Inspection, key: str):
    base = _default_pixel_thr(ins)
    lo = float(np.floor(min(ins.patch_map.min(), base) - 0.5))
    hi = float(np.ceil(max(ins.patch_map.max(), base) + 0.5))
    c1, c2 = st.columns(2)
    alpha = c1.slider("오버레이 투명도", 0.0, 1.0, 0.45, 0.05, key=f"wc_seg_alpha_{key}")
    thr = c2.slider("픽셀 기준", lo, hi, base, 0.05, key=f"wc_seg_thr_{key}",
                    help=f"기본값 {base:.2f} = 정상 이미지 히트맵 최고점의 95% 지점. 화면만 바뀌고 저장된 기준은 그대로")
    img, info = Inspector.segment(ins.image_path, ins.patch_map, thr, alpha=alpha, width=SEG_IMG_WIDTH)
    st.image(img, width=SEG_IMG_WIDTH)
    reg_txt = (", ".join(f"{pos} {_pct(a)}" for a, pos in info["regions"][:3]) if info["regions"] else "없음")
    moved = "" if abs(thr - base) < 1e-9 else f" (기본값 {base:.2f}에서 바꿈)"
    st.caption(f"🗺️ 픽셀 기준 {thr:.2f}{moved} · 마스크 {info['area_pct']:.1f}% · 영역 {len(info['regions'])}곳: {reg_txt}")


def _category_chooser(post: Optional[Callable]):
    ss = _ss()
    n = ss.wc_need_cat
    cats = reg.categories()
    ranked = [c for c, _ in n["pred"]["ranked"]]
    st.warning(f"❓ `{n['name']}`의 카테고리를 확실히 알 수 없습니다 "
               f"(1위 {ranked[0]} {n['pred']['cos']:.2f} < 기준 {n['pred']['threshold']:.2f})")
    st.image(n["path"], width=PANEL_IMG_WIDTH)
    cat = st.selectbox("카테고리 선택", cats, index=cats.index(ranked[0]), key=f"wc_needcat_{n['path']}",
                       format_func=lambda c: f"{c} ({dict(n['pred']['ranked'])[c]:.2f})")
    if st.button("이 카테고리로 검사", type="primary", use_container_width=True, key="wc_needcat_go"):
        reply = choose_category(cat)
        if post is not None:
            post("assistant", reply)
        st.rerun()


def render_panel(post: Optional[Callable] = None):
    """오른쪽 패널: 모드·카테고리 · 판정 · segmentation(슬라이더 2개) · 기준·메모리 · 초기화."""
    ss = _ss()
    st.markdown("### 🧪 WinCLIP 검사")
    if not ss.wc_engine_loaded:
        st.info("상단의 **WinCLIP 검사**에서 일반/적응형을 고르고 이미지를 올리거나, "
                "\"적응형 검사해줘\" · \"winclip 검사해줘\"와 함께 이미지를 올리면 여기에 결과가 표시됩니다.")
        return
    insp = inspector()
    ins: Optional[Inspection] = ss.wc_current
    with st.container(height=640):
        if ss.wc_need_cat is not None:
            _category_chooser(post)
            return
        if ins is None:
            st.caption("이미지를 올리면 판정합니다.")
            return
        mode = ins.mode
        if ss.wc_check is not None and not ins.reviewed:
            _store_tabs(ins, post)  # 우측 패널 상단: 결함 DB 저장 탭
            st.divider()
        st.caption(f"VisA · **{ins.category}** · {MODE_NAMES[mode]} 검사"
                   + (" (메모리 읽기 전용)" if mode == "general" else " (검수할수록 기준이 맞춰짐)"))
        cats = reg.categories()
        new_cat = st.selectbox("카테고리", cats, index=cats.index(ins.category), key=f"wc_cat_{ins.image_id}",
                               help="분류기 결과가 틀렸으면 바꾸세요. 고른 카테고리 메모리로 다시 판정합니다",
                               disabled=ins.reviewed and mode == "adaptive")
        if new_cat != ins.category:
            reply = choose_category(new_cat)
            if post is not None:
                post("assistant", reply)
            st.rerun()
        if ins.image_id in ss.wc_seg_on:
            _seg_panel(ins)
        else:
            st.image(Inspector.side_by_side(ins.image_path, ins.patch_map, width=CANVAS_WIDTH - 4),
                     caption="원본 | heatmap (진할수록 이상)", width=CANVAS_WIDTH)  # 패널 안쪽 폭(약 370px)보다 좁게
            if st.button("🗺️ 결함 위치 보기", use_container_width=True, key=f"wc_seg_btn_{ins.image_id}"):
                reply = _seg_reply(ins)
                if post is not None:
                    post("user", "결함 위치 보여줘")
                    post("assistant", reply)
                st.rerun()
        state = "" if mode == "general" else (" · 검수 완료" if ins.reviewed else " · 검수 대기")
        m = st.columns(2)
        m[0].metric("판정", ("🔴 결함" if ins.is_defect else "🟢 정상") + state)
        m[1].metric("점수", f"{ins.score:.2f}", f"{ins.score - ins.threshold:+.2f} (기준 대비)", delta_color="inverse")
        if pending() is not None and ss.wc_check is None:
            _review_buttons(ins, post)
            st.caption("채팅으로도 검수: 맞아 / 아니 정상이야 / 결함이야 / 저장하지 마 / 왜?")
        status = insp.status(ins.category, mode)
        m = st.columns(3)
        m[0].metric("판정 기준", f"{status['threshold']:.2f}")
        pt = status["pixel_threshold"]
        m[1].metric("픽셀 기준", f"{pt:.2f}" if np.isfinite(pt) else "-", help="정상 이미지 히트맵 최고점의 95% 지점")
        m[2].metric("메모리", f"정상 {status['n_normal']} · 결함 {status['n_defect']}",
                    view.mix_text(status["lam"], status["active"]), delta_color="off")
        if mode == "adaptive":
            hist = status["history"]
            if len(hist) >= 2:
                df = pd.DataFrame({"검수 누적 이미지 수": [h["n_normal"] + h["n_defect"] for h in hist],
                                   "threshold": [h["threshold"] for h in hist]}).drop_duplicates("검수 누적 이미지 수", keep="last")
                st.caption(f"{ins.category} 검수 누적에 따른 threshold 변화")
                st.line_chart(df, x="검수 누적 이미지 수", y="threshold", height=130)
            c1, c2 = st.columns(2)
            if c1.button("↺ 초기 상태로", use_container_width=True, key="wc_panel_reset_seed",
                         help=f"{ins.category} 적응형 메모리를 초기 상태(정상 30 · 결함 3)로 되돌립니다"):
                insp.reset(ins.category, "seed")
                ss.wc_current, ss.wc_check = None, None
                st.toast(f"{ins.category} 적응형 메모리를 초기 상태로 되돌렸습니다.")
                st.rerun()
            if c2.button("⌫ 완전 초기화", use_container_width=True, key="wc_panel_reset_empty",
                         help=f"{ins.category} 적응형 메모리를 비우고 zero-shot부터 시작합니다"):
                insp.reset(ins.category, "empty")
                ss.wc_current, ss.wc_check = None, None
                st.toast(f"{ins.category} 적응형 메모리를 비웠습니다.")
                st.rerun()
