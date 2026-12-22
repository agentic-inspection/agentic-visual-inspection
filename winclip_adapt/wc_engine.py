"""데모 앱용 판정 엔진: 이미지 1장 판정 → 채팅 검수 반영 → 메모리 저장.

- WinCLIP 모델은 엔진 생성 시 한 번만 올림 (Streamlit에서는 st.cache_resource로 공유)
- 메모리는 memory/에 저장되어 앱을 다시 켜도 이어짐
- reset("seed"): 미리 채운 메모리(memory_seed/)로 되돌림, reset("empty"): 빈 메모리(zero-shot)
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

import wc_config as config
import wc_data as data
from memory_bank import MemoryBank
from scorer import GRID, AdaptiveScorer, Batch
from winclip_model import WinCLIP, harmonic_aggregate

SEED_DIR = os.path.join(config.BASE_DIR, "memory_seed")
POOL_PATH = os.path.join(SEED_DIR, "demo_pool.json")


@dataclass
class Inspection:
    """이미지 1장 판정 결과. 검수 전까지 엔진이 보관."""
    image_id: str
    image_path: str
    batch: Batch
    scored: dict
    score: float
    threshold: float
    is_defect: bool
    active: bool
    lam: float
    patch_map: np.ndarray            # (g, g) 최종 heatmap
    gt_label: Optional[int] = None   # 데모 풀 이미지면 정답 (발표자 확인용)
    reviewed: bool = False
    info: Dict = field(default_factory=dict)
    # 1116 추가 (다중 카테고리 · 일반/적응형 · segmentation). 기존 Engine은 기본값 그대로 씀
    category: str = config.CATEGORY
    mode: str = "adaptive"                 # general (읽기 전용) / adaptive
    pixel_threshold: float = float("nan")  # segmentation 기본 기준 (판정 시점 메모리의 정상 map 최고점 P95)


def upload_image_id(path: str) -> str:
    with open(path, "rb") as f:
        h = hashlib.md5(f.read()).hexdigest()[:10]
    return f"upload/{os.path.basename(path)}_{h}"


def region_name(row: int, col: int, g: int = GRID) -> str:
    v = ("상단", "중앙", "하단")[min(row * 3 // g, 2)]
    h = ("왼쪽", "가운데", "오른쪽")[min(col * 3 // g, 2)]
    return f"{v} {h}"


class Engine:
    def __init__(self, memory_dir: str = config.MEMORY_DIR):
        self.memory_dir = memory_dir
        self.lock = threading.RLock()
        self.model = WinCLIP()
        self.scorer = self._load_or_seed()
        self.pool = self._load_pool()

    # ---- 메모리 ----
    def _load_or_seed(self) -> AdaptiveScorer:
        if os.path.exists(os.path.join(self.memory_dir, "images.json")):
            return AdaptiveScorer.load(self.memory_dir)
        if os.path.exists(os.path.join(SEED_DIR, "images.json")):
            shutil.copytree(SEED_DIR, self.memory_dir, dirs_exist_ok=True)
            return AdaptiveScorer.load(self.memory_dir)
        sc = AdaptiveScorer(MemoryBank())
        sc.refresh()
        return sc

    def reset(self, mode: str = "seed"):
        with self.lock:
            if os.path.isdir(self.memory_dir):
                shutil.rmtree(self.memory_dir)
            if mode == "seed" and os.path.exists(os.path.join(SEED_DIR, "images.json")):
                shutil.copytree(SEED_DIR, self.memory_dir)
                self.scorer = AdaptiveScorer.load(self.memory_dir)
            else:
                self.scorer = AdaptiveScorer(MemoryBank())
                self.scorer.refresh()
                self.scorer.save(self.memory_dir)

    def _load_pool(self) -> List[dict]:
        if not os.path.exists(POOL_PATH):
            return []
        with open(POOL_PATH) as f:
            return json.load(f)

    def status(self) -> dict:
        st = self.scorer.state
        bank = self.scorer.bank
        return {"n_normal": bank.count("normal"), "n_defect": bank.count("defect"), "lam": st.lam,
                "threshold": st.threshold, "active": st.active,
                "history": [h for h in self.scorer.history if h.get("active")]}

    # ---- 판정 ----
    @torch.no_grad()
    def featurize(self, image_id: str, path: str) -> Batch:
        feats = self.model.encode_images(self.model.preprocess([data.load_image(path)]))
        text_map = {k: harmonic_aggregate(self.model.text_scores(feats.window_emb[k]), self.model.masks[k],
                                          self.model.grid).float().cpu() for k in self.model.scales}
        levels = {lv: (feats.patch_emb if k is None else feats.window_emb[k]).half().cpu()
                  for lv, k in config.LEVELS.items()}
        return Batch([image_id], levels, text_map, self.model.text_scores(feats.image_emb).float().cpu())

    def inspect(self, path: str, image_id: Optional[str] = None, gt_label: Optional[int] = None) -> Inspection:
        image_id = image_id or upload_image_id(path)
        with self.lock:
            one = self.featurize(image_id, path)
            scored = self.scorer.score(one)
            st = self.scorer.state
            score = float(scored["image_score"][0])
            pm = scored["final_map"][0].float().cpu().numpy()
        r, c = np.unravel_index(int(pm.argmax()), pm.shape)
        return Inspection(image_id, path, one, scored, score, st.threshold, score > st.threshold, st.active,
                          st.lam, pm, gt_label, info={"peak_region": region_name(r, c), "peak_rc": (int(r), int(c)),
                                                       "in_memory": image_id in self.scorer.bank})

    # ---- 검수 반영 ----
    def apply_review(self, ins: Inspection, is_defect: Optional[bool], source: str = "chat") -> dict:
        """is_defect=None이면 저장 안 함. 반환: 저장 결과와 threshold 변화."""
        if ins.reviewed:
            return {"ok": False, "message": "이미 검수한 이미지입니다."}
        before = self.scorer.state.threshold
        if is_defect is None:
            ins.reviewed = True
            return {"ok": True, "stored": None, "before": before, "after": before}
        with self.lock:
            if ins.image_id in self.scorer.bank:
                ins.reviewed = True
                return {"ok": False, "message": "이미 메모리에 있는 이미지라 다시 저장하지 않았습니다."}
            record = {"pred": int(ins.is_defect), "review": 1 if is_defect == ins.is_defect else 2,
                      "score": ins.score, "threshold": ins.threshold, "image_path": ins.image_path,
                      "source": source}
            stored = self.scorer.add_reviewed(ins.batch, is_defect=is_defect, record=record, scored=ins.scored)
            self.scorer.save(self.memory_dir)
            after = self.scorer.state
        ins.reviewed = True
        return {"ok": True, "stored": "defect" if is_defect else "normal", "windows": stored,
                "before": before, "after": after.threshold, "active": after.active,
                "n_normal": self.scorer.bank.count("normal"), "n_defect": self.scorer.bank.count("defect")}

    # ---- 화면용 ----
    @staticmethod
    def overlay(path: str, patch_map: np.ndarray, width: int = 640) -> Image.Image:
        """원본 위에 heatmap 상위 절반만 빨갛게 (진할수록 이상)."""
        img = data.load_image(path)
        h = int(img.height * width / img.width)
        img = img.resize((width, h))
        m = torch.from_numpy(patch_map)[None, None].float()
        v = torch.nn.functional.interpolate(m, size=(h, width), mode="bilinear", align_corners=False)[0, 0].numpy()
        v = (v - v.min()) / (v.max() - v.min() + 1e-8)
        alpha = (np.clip((v - 0.5) / 0.5, 0, 1) * 0.85)[..., None]
        red = np.array([227, 73, 72], dtype=np.float32)
        out = np.asarray(img, dtype=np.float32) * (1 - alpha) + red * alpha
        return Image.fromarray(out.astype(np.uint8))
