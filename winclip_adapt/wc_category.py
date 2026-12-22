"""WinCLIP 검사용 카테고리 분류 (기존 시스템의 CLIP prototype 분류기 사본 사용).

- 코드: 1116/category_cls/clip_category.py (원본 /opt/agentic-visual-inspection/external/clip_category.py 사본, 수정 없음)
- 저장소: datasets.json의 classifier.store (VisA 12개, train 정상 10장 평균). 운영 prototype_store.pt는 쓰지 않음
- 에이전트 검사(vision.py)도 같은 이름의 'clip_category' 모듈을 쓰므로, 여기서는 별도 이름으로 불러오고
  환경 변수(VISA_PROTO_STORE)를 바꾸지 않음 → 서로 섞이지 않음
반환: {"category": 카테고리 또는 None(unknown), "raw": 1위, "cos": 1위 코사인, "threshold", "ranked": [(카테고리, 코사인)...]}
"""
from __future__ import annotations

import importlib.util
import threading
from typing import Optional

import wc_registry as reg

_LOCK = threading.Lock()
_CLF = {}


def _load(ds: str):
    cfg = reg.classifier(ds)
    spec = importlib.util.spec_from_file_location(f"wc_clip_category_{ds}", cfg["code"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.STORE_PATH = cfg["store"]                # 생성자가 모듈 전역 STORE_PATH를 읽음
    clf = mod.CLIPCategoryClassifier()
    assert clf.store.path == cfg["store"], (clf.store.path, cfg["store"])
    clf.threshold = float(cfg["unknown_threshold"])
    missing = set(reg.categories(ds)) - set(clf.list_categories())
    assert not missing, f"분류기 저장소에 없는 카테고리: {sorted(missing)}"
    return clf


def get(ds: Optional[str] = None):
    ds = ds or reg.default_dataset()
    with _LOCK:
        if ds not in _CLF:
            _CLF[ds] = _load(ds)
        return _CLF[ds]


def predict(path: str, ds: Optional[str] = None) -> dict:
    ds = ds or reg.default_dataset()
    clf = get(ds)
    r = clf.predict(path)
    cats = set(reg.categories(ds))
    ranked = sorted(((c, v) for c, v in r["per_category"].items() if c in cats), key=lambda x: -x[1])
    raw, cos = ranked[0]
    return {"category": raw if cos >= clf.threshold else None, "raw": raw, "cos": cos,
            "threshold": clf.threshold, "ranked": ranked}
