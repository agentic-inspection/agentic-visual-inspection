"""검사 로그 저장과 PDF 생성. Streamlit에 의존하지 않습니다."""
from __future__ import annotations

import os
import io
import json
import textwrap
from datetime import datetime
from threading import RLock
from PIL import Image, ImageDraw, ImageFont
from config import BASE_DIR, RECENT_LOG_PATH

_LOG_LOCK = RLock()


def append_log(entry, log_path=RECENT_LOG_PATH):
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    with _LOG_LOCK:
        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _load_logs_for_session(session_id: str, log_path: str) -> list[dict]:
    items = []
    if not session_id or not os.path.exists(log_path):
        return items

    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("session_id") == session_id:
                items.append(obj)
    return items


def build_summary_pdf_pil(session_id: str, log_path: str) -> bytes:
    """
    요약형 PDF (멀티페이지) - PIL 기반
    - Page 1: 헤더 + 텍스트(자동 줄바꿈, 페이지 넘김)
    - Page 2: 원본/세그(오버레이 or rgbmask) 크게 (있을 때)
    """
    font_path = os.path.join(BASE_DIR, "NanumGothic.ttf")
    logs = _load_logs_for_session(session_id, log_path)
    if not logs:
        raise ValueError("해당 session_id의 로그가 없습니다. (먼저 inference 실행해서 로그를 생성하세요)")

    last = logs[-1]

    # ---- 텍스트 ----
    output_text = last.get("outputtext", "") or ""
    cat = (
        # last.get("forcecategory")  # 너 log_entry 쓰는 키가 forcecategory라면 우선 이걸 쓰는 게 자연스러움
        last.get("category")
        or last.get("router_category")
        or "unknown"
    )
    task = last.get("task") or last.get("router_task") or "AUTO"
    ts = last.get("ts", "")

    # ---- 이미지 경로 ----
    img_path = last.get("imagepath") or last.get("imagepath_abs")

    segjson = last.get("segjson") or {}
    overlay_path = (
        last.get("overlaypath")
        or last.get("overlay_image_path")
        or last.get("overlay")
        or segjson.get("overlayimprovedpath")
        or segjson.get("overlaypath")
        or segjson.get("rgbmaskpath")   # ✅ 컬러 마스크라도 있으면 2페이지에 넣기
    )

    # ---- 캔버스 크기 ----
    W, H = 1240, 1754  # A4 느낌

    # ---- 폰트 ----
    try:
        font_title = ImageFont.truetype(font_path, 28)
        font_body = ImageFont.truetype(font_path, 16)
        font_mono = ImageFont.truetype(font_path, 14)
    except Exception:
        font_title = ImageFont.load_default()
        font_body = ImageFont.load_default()
        font_mono = ImageFont.load_default()

    def new_page():
        page = Image.new("RGB", (W, H), "white")
        draw = ImageDraw.Draw(page)
        return page, draw

    pages = []

    # =========================
    # Page 1: Summary + Text
    # =========================
    page1, draw1 = new_page()

    y = 50
    draw1.text((60, y), "VisA Defect Report", fill="black", font=font_title)
    y += 52
    draw1.text((60, y), f"Session ID: {session_id}", fill="black", font=font_body); y += 26
    draw1.text((60, y), f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", fill="black", font=font_body); y += 26
    if ts:
        draw1.text((60, y), f"Log ts: {ts}", fill="black", font=font_body); y += 26
    draw1.text((60, y), f"Category: {cat}    Task: {task}", fill="black", font=font_body); y += 34

    # 구분선
    draw1.line((60, y, W-60, y), fill=(0, 0, 0), width=2)
    y += 22

    # ✅ 텍스트: 자동 줄바꿈 + 페이지 넘김
    # 너무 길면 다음 페이지로 넘어가게
    margin_x = 60
    top_y = y
    bottom_y = H - 80
    line_h = 24

    # paragraph 단위로 wrap
    wrapped_lines = []
    for para in output_text.splitlines():
        para = para.rstrip()
        if not para:
            wrapped_lines.append("")  # 빈 줄 유지
            continue
        wrapped_lines.extend(textwrap.wrap(para, width=95))  # 폭은 폰트/페이지에 따라 조절

    # 첫 페이지에 텍스트가 너무 많으면 Page 1에서도 추가 페이지 생성
    cur_page, cur_draw = page1, draw1
    for ln in wrapped_lines:
        if y > bottom_y:
            pages.append(cur_page)
            cur_page, cur_draw = new_page()
            # continuation header
            y = 50
            cur_draw.text((60, y), "VisA Defect Report (cont.)", fill="black", font=font_body)
            y += 40
        cur_draw.text((margin_x, y), ln, fill="black", font=font_mono)
        y += line_h

    pages.append(cur_page)  # 마지막 텍스트 페이지 추가

    # =========================
    # Page 2: Images (Original / Seg)
    # =========================
    # ✅ 세그/오버레이가 있거나 원본이라도 있으면 이미지 페이지를 추가 (원하면 조건 조절 가능)
    if (img_path and os.path.exists(img_path)) or (overlay_path and os.path.exists(overlay_path)):
        page2, draw2 = new_page()

        y2 = 50
        draw2.text((60, y2), "Images", fill="black", font=font_title)
        y2 += 40

        # 2열 레이아웃
        top = 160
        gap = 40
        box_w = (W - 60*2 - gap) // 2
        left_x = 60
        right_x = left_x + box_w + gap

        def _fit_box_h(path: str, w: int, h_min=520, h_max=980):
            """이미지 비율 기반으로 적당한 박스 높이 산정"""
            if not path or not os.path.exists(path):
                return h_min
            try:
                im = Image.open(path)
                iw, ih = im.size
                if iw <= 0 or ih <= 0:
                    return h_min
                target_h = int(w * (ih / iw))  # box_w에 맞춘 높이
                return max(h_min, min(h_max, target_h))
            except Exception:
                return h_min

        h_left = _fit_box_h(img_path, box_w)
        h_right = _fit_box_h(overlay_path, box_w)

        # 두 박스 높이를 맞추되, 너무 커지지 않게
        box_h = min(max(h_left, h_right), 980)

        def _paste_fit(draw, page, path: str, x: int, y0: int, w: int, h: int, title: str):
            draw.text((x, y0 - 28), title, fill="black", font=font_body)
            draw.rectangle([x, y0, x + w, y0 + h], outline="black", width=2)

            if path and os.path.exists(path):
                try:
                    im = Image.open(path).convert("RGB")
                    im.thumbnail((w, h))  # 비율 유지
                    px = x + (w - im.size[0]) // 2
                    py = y0 + (h - im.size[1]) // 2
                    page.paste(im, (px, py))
                except Exception:
                    draw.text((x + 10, y0 + h // 2), "(failed to open image)", fill="black", font=font_body)
            else:
                draw.text((x + 10, y0 + h // 2), "(image not found)", fill="black", font=font_body)

        _paste_fit(draw2, page2, img_path, left_x, top, box_w, box_h, "Original")
        _paste_fit(draw2, page2, overlay_path, right_x, top, box_w, box_h, "Seg/Overlay (if available)")

        pages.append(page2)

    # =========================
    # Save multi-page PDF
    # =========================
    pdf_buf = io.BytesIO()
    # ✅ 멀티페이지 핵심: save_all=True + append_images
    pages[0].save(pdf_buf, format="PDF", save_all=True, append_images=pages[1:])
    pdf_buf.seek(0)
    return pdf_buf.getvalue()
