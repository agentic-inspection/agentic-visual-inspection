"""
Real-IAD 카테고리 분류기 (CLIP prototype 방식).

clip_category.py 와 완전히 같은 방식이고, 다른 것은 스토어 파일뿐이다.
    VisA     : /opt/agentic-visual-inspection/external/prototype_store.pt          (건드리지 않음)
    Real-IAD : /opt/agentic-visual-inspection/external/realiad_prototype_store_mv.pt

스토어를 분리한 이유: VisA 의 'pcb1' 과 Real-IAD 의 'pcb' 처럼 이름이 비슷한 카테고리가
한 스토어에 섞이면 서로를 끌어당길 수 있어서다.

CLIP 모델 자체는 clip_category 의 싱글톤을 그대로 재사용한다.
  - 전처리/정규화가 100% 동일해야 프로토타입 호환이 유지된다
  - ViT-B-16 을 GPU 에 두 번 올리지 않는다

★ 멀티뷰 ★
Real-IAD 는 한 샘플을 5방향(C1~C5)에서 찍는다. 그래서
  - 프로토타입: 카테고리당 뷰별로 5개 (build_realiad_prototypes_mv.py 생성)
    카테고리 점수 = 그 카테고리 뷰 5개와의 cosine 중 최대값.
    5뷰를 평균낸 벡터 1개를 쓰지 않는 이유는 정면과 측면이 CLIP 임베딩상 멀어서
    평균이 어느 뷰와도 안 닮은 벡터가 되기 때문.
  - 입력: 1~5장 아무 개수나 받는다. 여러 장이면 장별 카테고리 점수를 평균낸다.
    (max 가 아니라 평균인 이유: 어차피 같은 물체라 모든 뷰가 증거고,
     max 는 이상한 한 장이 결과를 뒤집을 수 있다.)

구형 스토어(realiad_prototype_store.pt, C1 전용 벡터 1개)도 그대로 읽는다.

VisA/MVTec 3D-AD 와 달리 subprocess 가 필요 없다(같은 프로세스, 같은 CLIP).
"""

import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Union

import torch

sys.path.insert(0, "/opt/agentic-visual-inspection/external")
import clip_category as _cc

STORE_PATH = os.environ.get(
    "REALIAD_PROTO_STORE", "/opt/agentic-visual-inspection/external/realiad_prototype_store_mv30.pt")   # 30종 x 5뷰 (이전 6종: _mv.pt)
# 멀티뷰 스토어가 없으면 구형 단일뷰 스토어로 물러난다.
LEGACY_STORE_PATH = os.environ.get(
    "REALIAD_PROTO_STORE_LEGACY", "/opt/agentic-visual-inspection/external/realiad_prototype_store.pt")
# VisA 와 동일한 임계값. 검증에서 6종 120장 전부 0.945 이상이라 여유가 크다.
UNKNOWN_THRESHOLD = float(os.environ.get("REALIAD_UNKNOWN_THR", "0.87"))
# 한 번에 받을 수 있는 최대 이미지 수 (Real-IAD 는 5뷰)
MAX_VIEWS = int(os.environ.get("REALIAD_MAX_VIEWS", "5"))


def _as_path_list(image_paths: Union[str, Sequence[str]]) -> List[str]:
    """str 한 개 / 리스트 / 콤마 구분 문자열을 전부 경로 리스트로 정규화한다.

    에이전트 도구는 LLM 이 인자를 채우기 때문에 "a.jpg, b.jpg" 같은 문자열로
    들어오는 경우가 있다. 여기서 한 번에 흡수한다.
    """
    if isinstance(image_paths, str):
        parts = [p.strip() for p in image_paths.split(",")] if "," in image_paths \
            else [image_paths.strip()]
    else:
        parts = []
        for p in image_paths:
            parts.extend(_as_path_list(p))
    return [p for p in parts if p]


class RealIADCategoryClassifier:
    def __init__(self):
        # CLIP 모델/전처리는 clip_category 싱글톤에서 빌려 쓰고, 스토어만 따로 연다.
        self._base = _cc.get_classifier()
        self.device = self._base.device
        self.threshold = UNKNOWN_THRESHOLD

        path = STORE_PATH if os.path.isfile(STORE_PATH) else LEGACY_STORE_PATH
        self.store_path = path
        raw = torch.load(path, map_location="cpu", weights_only=False)

        # {cat: {view: Tensor}} 로 통일한다. 구형은 뷰가 하나뿐인 것으로 취급.
        self.protos: Dict[str, Dict[str, torch.Tensor]] = {}
        for cat, rec in raw.items():
            if "views" in rec:
                self.protos[cat] = {vw: r["visual"].to(self.device)
                                    for vw, r in rec["views"].items()}
            else:
                self.protos[cat] = {"C1": rec["visual"].to(self.device)}

        self.multiview = any(len(v) > 1 for v in self.protos.values())
        nviews = sorted({len(v) for v in self.protos.values()})
        print(f"[realiad_category] 스토어 {path} (멀티뷰={'예' if self.multiview else '아니오'}, "
              f"카테고리당 뷰 {nviews})")
        print(f"[realiad_category] 등록된 카테고리: {self.list_categories()}")

    def list_categories(self) -> List[str]:
        return list(self.protos.keys())

    @torch.no_grad()
    def _score_one(self, image_path: str) -> Dict[str, Any]:
        """이미지 1장 -> {카테고리: 최고 cosine}, 그리고 어느 뷰가 맞았는지."""
        v = self._base._encode(image_path)              # 전처리 + 정규화 동일
        scores, best_view = {}, {}
        for cat, views in self.protos.items():
            names = list(views.keys())
            M = torch.stack([views[n] for n in names], 0)
            sims = M @ v                                # 둘 다 정규화돼 있어 cosine
            j = int(torch.argmax(sims).item())
            scores[cat] = float(sims[j].item())         # 뷰 5개 중 최대
            best_view[cat] = names[j]
        return {"scores": scores, "best_view": best_view}

    @torch.no_grad()
    def predict(self, image_paths: Union[str, Sequence[str]]) -> Dict[str, Any]:
        """이미지 1~5장을 받아 카테고리를 판정한다.

        clip_category.CLIPCategoryClassifier.predict 와 같은 키를 그대로 반환하므로
        기존 호출부(1장)는 아무 것도 안 바꿔도 동일하게 동작한다.
        """
        cats = self.list_categories()
        if not cats:
            return {"category": "unknown", "confidence": 0.0, "raw_category": None,
                    "is_unseen": True, "ood_threshold": self.threshold,
                    "n_images": 0, "per_image": []}

        paths = _as_path_list(image_paths)
        missing = [p for p in paths if not os.path.isfile(p)]
        paths = [p for p in paths if os.path.isfile(p)]
        if not paths:
            raise FileNotFoundError(f"유효한 이미지가 없습니다: {missing}")
        if len(paths) > MAX_VIEWS:
            print(f"[realiad_category] {len(paths)}장 중 앞 {MAX_VIEWS}장만 사용합니다.")
            paths = paths[:MAX_VIEWS]

        per_image = []
        for p in paths:
            r = self._score_one(p)
            top = max(r["scores"], key=r["scores"].get)
            per_image.append({
                "imagepath": p,
                "category": top,
                "confidence": r["scores"][top],
                "matched_view": r["best_view"][top],
                "scores": r["scores"],
            })

        # 장별 카테고리 점수를 평균낸 뒤 argmax
        agg = {c: sum(d["scores"][c] for d in per_image) / len(per_image) for c in cats}
        raw_category = max(agg, key=agg.get)
        max_cos = float(agg[raw_category])
        is_unseen = max_cos < self.threshold

        return {
            "category": "unknown" if is_unseen else raw_category,
            "confidence": max_cos,
            "raw_category": raw_category,
            "is_unseen": is_unseen,
            "ood_threshold": self.threshold,
            "n_images": len(per_image),
            "missing": missing,
            # 장별 판정이 갈리면 여기서 확인할 수 있다
            "per_image": [{k: d[k] for k in ("imagepath", "category", "confidence",
                                             "matched_view")} for d in per_image],
            "per_category": agg,
        }


_CLF: Optional[RealIADCategoryClassifier] = None


def get_realiad_classifier() -> RealIADCategoryClassifier:
    global _CLF
    if _CLF is None:
        _CLF = RealIADCategoryClassifier()
    return _CLF


def predict_category_realiad(image_paths: Union[str, Sequence[str]]) -> Dict[str, Any]:
    """new_agent_0926.predict_category() 에서 source='realiad' 일 때 호출된다.

    이미지 1장(str)이든 여러 장(list)이든 받는다.
    """
    return get_realiad_classifier().predict(image_paths)


if __name__ == "__main__":
    import json
    if len(sys.argv) < 2:
        print("사용법: python realiad_category.py <이미지경로> [이미지경로 ...]")
        sys.exit(1)
    r = predict_category_realiad(sys.argv[1:])
    r.pop("per_category", None)
    print(json.dumps(r, ensure_ascii=False, indent=2))
