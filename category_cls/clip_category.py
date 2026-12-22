"""
clip_category.py

운영용 CLIP prototype 카테고리 분류기.
실험에서 검증된 로직(visual prototype + cosine similarity + unknown threshold)을
실제 시스템(new_agent_0514.py)에 끼울 수 있게 정리한 모듈.

핵심 동작
---------
- CLIP(ViT-B/16)을 black-box로 사용, 학습 없음
- 카테고리별 '대표 벡터(prototype)'를 prototype_store.pt 에 저장
- predict() : new_agent_0514.predict_category() 와 동일한 dict 형태 반환
- add_category() : 신규 제품을 재학습 없이 즉시 등록

사용 예
-------
    from clip_category import get_classifier, predict_category_clip
    # 최초 1회: 기존 6종 등록
    clf = get_classifier()
    clf.add_category("candle", ["/path/a.jpg", "/path/b.jpg", ...])
    # 추론
    result = predict_category_clip("/path/test.jpg")
"""



import os
import glob
import threading
from typing import List, Dict, Any, Optional

import torch
import torch.nn.functional as F
from PIL import Image

try:
    import open_clip
except ImportError:
    open_clip = None


# =========================
# 설정 (환경변수로 덮어쓰기 가능)
# =========================
STORE_PATH = os.environ.get("VISA_PROTO_STORE",
                            "/opt/agentic-visual-inspection/external/prototype_store.pt")
CLIP_MODEL = os.environ.get("VISA_CLIP_MODEL", "ViT-B-16")
CLIP_PRETRAINED = os.environ.get("VISA_CLIP_PRETRAINED", "openai")
CLIP_DEVICE = os.environ.get("VISA_CLIP_DEVICE", "cuda:0")
# 이력: 0.93 은 정상/불량 제품을 unknown 으로 오판해서 한때 0.87 로 낮췄다.
# 2026-09-14 0.95 로 상향. 목적은 미등록 제품(macaroni2, pcb2~4, pipe_fryum)이
# 형제 프로토타입(macaroni1, pcb1, fryum)에 끌려 known 으로 판정되는 것을 막는 것.
# test/good 20장씩 측정한 결과:
#   0.87 -> 미등록 차단 62/100, 등록 오판 0/140
#   0.98 -> 미등록 차단 100/100, 등록 오판 35/140 (pcb1 이 20장 전멸)
# pcb1 은 n=1 이라 평균 cos 0.9522 로 혼자 낮다. 10장으로 재등록하면 올라갈 여지가 있다.
# 되돌리려면 VISA_UNKNOWN_THR 로 덮어쓰면 된다.
UNKNOWN_THRESHOLD = float(os.environ.get("VISA_UNKNOWN_THR", "0.95"))

IMG_EXTS = ("*.JPG", "*.jpg", "*.png", "*.jpeg", "*.bmp")

def list_images(folder: str) -> List[str]:
    files = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(files)


# =========================
# Prototype 저장소
# =========================
class _Store:
    def __init__(self, path: str):
        self.path = path
        self.data: Dict[str, Dict[str, Any]] = {}   # cat -> {visual: Tensor, n: int}
        self._lock = threading.Lock()
        self._load()

    def _load(self):
        if os.path.exists(self.path):
            try:
                self.data = torch.load(self.path, map_location="cpu")
            except Exception as e:
                print(f"[clip_category] store load 실패, 빈 상태로 시작: {e}")
                self.data = {}

    def _save(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"
        torch.save(self.data, tmp)
        os.replace(tmp, self.path)

    def categories(self) -> List[str]:
        return list(self.data.keys())

    def has(self, cat: str) -> bool:
        return cat in self.data

    def get(self, cat: str):
        return self.data.get(cat)

    def upsert(self, cat: str, visual: torch.Tensor, n: int):
        with self._lock:
            self.data[cat] = {"visual": visual.detach().cpu(), "n": int(n)}
            self._save()

    def remove(self, cat: str) -> bool:
        with self._lock:
            if cat in self.data:
                del self.data[cat]
                self._save()
                return True
        return False


# =========================
# 분류기
# =========================
class CLIPCategoryClassifier:
    def __init__(self):
        if open_clip is None:
            raise ImportError("open_clip 필요: pip install open_clip_torch")
        self.device = CLIP_DEVICE if torch.cuda.is_available() else "cpu"
        self.threshold = UNKNOWN_THRESHOLD
        print(f"[clip_category] CLIP {CLIP_MODEL} 로드 ({self.device})")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL, pretrained=CLIP_PRETRAINED)
        self.model = self.model.to(self.device).eval()
        self.store = _Store(STORE_PATH)
        print(f"[clip_category] 등록된 카테고리: {self.store.categories()}")

    @torch.no_grad()
    def _encode(self, image_path: str) -> torch.Tensor:
        img = Image.open(image_path).convert("RGB")
        x = self.preprocess(img).unsqueeze(0).to(self.device)
        return F.normalize(self.model.encode_image(x), dim=-1).squeeze(0)

    @torch.no_grad()
    def _mean_proto(self, image_paths: List[str]):
        feats = []
        for p in image_paths:
            if os.path.exists(p):
                try:
                    feats.append(self._encode(p))
                except Exception as e:
                    print(f"[clip_category] 인코딩 실패 {p}: {e}")
        if not feats:
            raise ValueError("유효한 이미지가 없습니다.")
        proto = F.normalize(torch.stack(feats, 0).mean(0), dim=-1)
        return proto, len(feats)

    # ---- 신규/기존 카테고리 등록 (재학습 없음) ----
    def add_category(self, category: str, image_paths: List[str]) -> Dict[str, Any]:
        proto, n = self._mean_proto(image_paths)
        self.store.upsert(category, proto, n)
        print(f"[clip_category] '{category}' 등록 ({n}장) — 재학습 없음")
        return {"category": category, "n_samples": n}

    def add_category_from_folder(self, category: str, folder: str,
                                 max_images: int = 10) -> Dict[str, Any]:
        imgs = list_images(folder)[:max_images]
        return self.add_category(category, imgs)

    def update_category(self, category: str, new_image_paths: List[str]) -> Dict[str, Any]:
        rec = self.store.get(category)
        new_proto, n_new = self._mean_proto(new_image_paths)
        if rec is None:
            return self.add_category(category, new_image_paths)
        n_old = rec["n"]
        old = rec["visual"].to(self.device)
        merged = F.normalize((n_old * old + n_new * new_proto) / (n_old + n_new), dim=-1)
        self.store.upsert(category, merged, n_old + n_new)
        print(f"[clip_category] '{category}' 갱신 (총 {n_old + n_new}장)")
        return {"category": category, "n_samples": n_old + n_new}

    def remove_category(self, category: str) -> bool:
        return self.store.remove(category)

    def list_categories(self) -> List[str]:
        return self.store.categories()

    # ---- 추론 (predict_category 와 동일한 dict 반환) ----
    @torch.no_grad()
    def predict(self, image_path: str) -> Dict[str, Any]:
        cats = self.store.categories()
        if not cats:
            return {"category": "unknown", "confidence": 0.0, "raw_category": None,
                    "is_unseen": True, "ood_threshold": self.threshold}

        v = self._encode(image_path)
        M = torch.stack([self.store.get(c)["visual"].to(self.device) for c in cats], 0)
        sims = M @ v                              # [C], 정규화돼서 cosine
        idx = int(torch.argmax(sims).item())
        raw_category = cats[idx]
        max_cos = float(sims[idx].item())
        is_unseen = max_cos < self.threshold

        return {
            "category": "unknown" if is_unseen else raw_category,
            "confidence": max_cos,
            "raw_category": raw_category,
            "is_unseen": is_unseen,
            "ood_threshold": self.threshold,
            # 디버깅용 (라우터는 위 5개만 사용)
            "per_category": {c: float(sims[i].item()) for i, c in enumerate(cats)},
        }


# =========================
# 싱글톤 + 편의 함수
# =========================
_CLF: Optional[CLIPCategoryClassifier] = None


def get_classifier() -> CLIPCategoryClassifier:
    global _CLF
    if _CLF is None:
        _CLF = CLIPCategoryClassifier()
    return _CLF


def predict_category_clip(image_path: str) -> Dict[str, Any]:
    """new_agent_0514.predict_category() 자리에 그대로 끼우는 함수."""
    return get_classifier().predict(image_path)


# =========================
# 최초 셋업: 기존 6종 등록 (데모용)
#   python clip_category.py --init
# =========================
if __name__ == "__main__":
    import sys

    DATA_ROOT = os.environ.get("VISA_DATASETROOT", "/opt/agentic-visual-inspection/external/VisA_pytorch/1cls")
    BASE_6 = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1"]

    if "--init" in sys.argv:
        clf = get_classifier()
        print("\n=== 기존 6종 prototype 등록 (데모 시작 상태) ===")
        for cat in BASE_6:
            folder = os.path.join(DATA_ROOT, cat, "train", "good")
            clf.add_category_from_folder(cat, folder, max_images=10)
        print(f"\n등록 완료: {clf.list_categories()}")
        print(f"unknown threshold = {clf.threshold}")
    else:
        clf = get_classifier()
        print(f"등록된 카테고리: {clf.list_categories()}")
        print("최초 등록하려면: python clip_category.py --init")