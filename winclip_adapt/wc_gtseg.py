"""WinCLIP 모드의 GT 학습 segmentation (1206, 카테고리별 모델).

모델 위치: seg_models/{dataset}/{category}.pt  (seg_gt_export.py가 실험 결과에서 골라 복사)
  - head    : 15×15 칸 결함 logit (WinCLIP patch feature + 히트맵 3장)  ← seg_gt_head.py
  - decoder : ResNet18(448×448) 특징으로 112×112까지 다듬음          ← seg_gt_hires.py
  - t, min_area: val에서 고른 확률 기준·최소 조각 크기
입력은 판정 때 이미 계산한 값만 씀 (Inspection.batch의 patch feature, Inspection.scored의 히트맵 3장, 원본 이미지).
히트맵을 입력으로 쓰므로 적응형 메모리가 바뀌면 마스크도 따라 바뀜. 모델 가중치 자체는 고정.

쓸 수 없는 경우 (available() False → 기존 히트맵 기준 방식 사용)
- 그 카테고리 모델 파일이 없음
- 메모리 정상 이미지가 N_MIN장 미만이라 히트맵이 정규화 전 zero-shot 값 (학습 때와 분포가 다름)
"""
from __future__ import annotations

import os
import threading
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

import wc_config as config
import wc_data as data
import wc_registry as reg
from seg_gt_head import SegHead
from seg_gt_hires import Backbone, HiresDecoder
from wc_engine import region_name

MODEL_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seg_models")
RED = np.array([227, 73, 72], dtype=np.float32)
EDGE = np.array([255, 30, 30], dtype=np.float32)
_lock = threading.Lock()
_models: Dict[Tuple[str, str], dict] = {}


def model_path(cat: str, ds: Optional[str] = None) -> str:
    return os.path.join(MODEL_ROOT, ds or reg.default_dataset(), f"{cat}.pt")


def has_model(cat: str, ds: Optional[str] = None) -> bool:
    return os.path.exists(model_path(cat, ds))


def available(ins) -> bool:
    return has_model(ins.category) and bool(ins.scored.get("active")) and ins.scored.get("visual_map") is not None


def _load(cat: str, ds: Optional[str] = None) -> dict:
    key = (ds or reg.default_dataset(), cat)
    with _lock:
        if key in _models:
            return _models[key]
        ck = torch.load(model_path(cat, ds), map_location="cpu", weights_only=False)
        dev = config.DEVICE
        h = ck["head"]
        head = SegHead(h["feat_dim"], h["use_feat"], h["use_map"]).to(dev).eval()
        head.load_state_dict(h["state_dict"])
        d = ck["decoder"]
        bb = Backbone().to(dev).eval()
        if d.get("backbone_state_dict"):
            bb.load_state_dict(d["backbone_state_dict"])
        dec = HiresDecoder().to(dev).eval()
        dec.load_state_dict(d["state_dict"])
        m = {"head": head, "bb": bb, "dec": dec, "f_mean": h["f_mean"].to(dev), "f_std": h["f_std"].to(dev),
             "img_size": d["img_size"], "t": float(ck["t"]), "min_area": float(ck["min_area"]),
             "variant": ck.get("variant", "hires"), "dev": dev, "eval": ck.get("eval", {})}
        _models[key] = m
        return m


def defaults(cat: str) -> dict:
    m = _load(cat)
    return {"t": m["t"], "min_area": m["min_area"], "variant": m["variant"], "eval": m["eval"]}


def load_img(m: dict, path: str) -> torch.Tensor:
    """원본 → (3, s, s) uint8 (학습 때와 같은 squash)."""
    s = m["img_size"]
    return torch.from_numpy(np.array(data.load_image(path).resize((s, s), Image.BILINEAR))).permute(2, 0, 1)


@torch.no_grad()
def forward(m: dict, patch: torch.Tensor, maps: torch.Tensor, imgs: torch.Tensor) -> torch.Tensor:
    """여러 장 한 번에. patch (B, g*g, D), maps (B, 3, g, g) = [final, text, visual], imgs (B, 3, s, s) uint8
    → (B, 112, 112) logit (CPU float)."""
    dev = m["dev"]
    b, n, _ = patch.shape
    g = int(round(n ** 0.5))
    f = (patch.to(dev).float() - m["f_mean"]) / m["f_std"]
    f = f.transpose(1, 2).reshape(b, -1, g, g)
    maps = maps.to(dev).float()
    prior = torch.cat([m["head"](f, maps), maps], 1)
    x = imgs.to(dev).float() / 255.0
    return m["dec"](m["bb"](x), prior)[:, 0].float().cpu()


@torch.no_grad()
def logit_map(ins) -> np.ndarray:
    """(112, 112) 결함 logit. Inspection마다 한 번만 계산해 ins.info에 보관."""
    if "gtseg_logit" in ins.info:
        return ins.info["gtseg_logit"]
    m = _load(ins.category)
    sc = ins.scored
    maps = torch.stack([sc["final_map"], sc["text_map"], sc["visual_map"]], 1)   # (1, 3, g, g)
    logit = forward(m, ins.batch.feats["patch"], maps, load_img(m, ins.image_path)[None])[0].numpy()
    ins.info["gtseg_logit"] = logit
    return logit


def prob_at(ins, hw) -> np.ndarray:
    lg = torch.from_numpy(logit_map(ins))[None, None]
    return torch.sigmoid(F.interpolate(lg, size=tuple(hw), mode="bilinear", align_corners=False))[0, 0].numpy()


def mask_of(prob: np.ndarray, t: float, min_area: float) -> np.ndarray:
    """확률 > t, 이미지 면적의 min_area% 보다 작은 조각은 지움 (학습 때 평가와 같은 규칙)."""
    mask = prob > t
    if min_area > 0 and mask.any():
        lab, n = ndimage.label(mask)
        sizes = ndimage.sum(np.ones_like(prob), lab, np.arange(1, n + 1))
        small = np.nonzero(sizes < min_area / 100 * mask.size)[0] + 1
        mask[np.isin(lab, small)] = False
    return mask


def mask_full(ins, t: Optional[float] = None) -> np.ndarray:
    """원본 해상도 결함 마스크 (bool). 검수에서 '분할 결과로 저장'할 때 색칠 마스크 대신 사용."""
    d = defaults(ins.category)
    w, h = data.load_image(ins.image_path).size
    return mask_of(prob_at(ins, (h, w)), d["t"] if t is None else t, d["min_area"])


def segment(ins, t: Optional[float] = None, alpha: float = 0.45, width: int = 420):
    """Inspector.segment와 같은 그림·정보 형식. 반환: (그림, {area_pct, regions, t, min_area})"""
    d = defaults(ins.category)
    t = d["t"] if t is None else t
    img = data.load_image(ins.image_path)
    img = img.resize((width, int(img.height * width / img.width)))
    h, w = img.height, img.width
    mask = mask_of(prob_at(ins, (h, w)), t, d["min_area"])
    base = np.asarray(img, dtype=np.float32)
    out = base.copy()
    out[mask] = base[mask] * (1 - alpha) + RED * alpha
    out[mask & ~ndimage.binary_erosion(mask, iterations=2)] = EDGE
    lab, n = ndimage.label(mask)
    regions = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        regions.append((100 * len(ys) / mask.size, region_name(int(ys.mean() * 15 / h), int(xs.mean() * 15 / w))))
    regions.sort(key=lambda x: -x[0])
    return Image.fromarray(out.astype(np.uint8)), {"area_pct": 100 * mask.mean(), "regions": regions,
                                                   "t": t, "min_area": d["min_area"]}
