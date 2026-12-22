"""결함 부위 색칠 (streamlit-drawable-canvas 0.9.3, 1116/vendor에 설치).

Streamlit 1.4x부터 내부 함수 image_to_url이 streamlit.elements.image → streamlit.elements.lib.image_utils로
옮겨지고 width 인자가 LayoutConfig로 바뀌어, 라이브러리 그대로는 배경 이미지를 못 띄움 (Step 0에서 확인).
→ 옛 자리에 새 함수를 이어 주는 shim을 붙인 뒤 사용. Streamlit 버전을 올리면 다시 확인 필요.
"""
from __future__ import annotations

import os
import sys
from typing import Optional

import numpy as np
from PIL import Image

VENDOR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vendor")
if VENDOR not in sys.path:
    sys.path.insert(0, VENDOR)

import streamlit.elements.image as _st_image  # noqa: E402

if not hasattr(_st_image, "image_to_url"):
    from streamlit.elements.lib.image_utils import image_to_url as _image_to_url
    from streamlit.elements.lib.layout_utils import LayoutConfig

    def _compat_image_to_url(image, width, clamp, channels, output_format, image_id):
        return _image_to_url(image, LayoutConfig(width=width), clamp, channels, output_format, image_id)

    _st_image.image_to_url = _compat_image_to_url

from streamlit_drawable_canvas import st_canvas  # noqa: E402


def paint(background: Image.Image, key: str, stroke_width: int = 18) -> Optional[np.ndarray]:
    """배경 위에 빨간 붓으로 칠하기. 반환: 화면 크기 bool 마스크 (아직 안 칠했으면 None)."""
    r = st_canvas(background_image=background, stroke_width=stroke_width, stroke_color="rgba(255, 0, 0, 0.55)",
                  fill_color="rgba(255, 0, 0, 0.55)", drawing_mode="freedraw", update_streamlit=True,
                  height=background.height, width=background.width, key=key)
    if r is None or r.image_data is None:
        return None
    m = r.image_data[..., 3] > 0
    return m if m.any() else None


def to_original(mask: np.ndarray, size_wh) -> np.ndarray:
    """화면 크기 마스크 → 원본 해상도 (nearest)."""
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(size_wh, Image.NEAREST)) > 127
