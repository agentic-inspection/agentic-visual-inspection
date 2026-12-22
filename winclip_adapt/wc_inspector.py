"""WinCLIP 검사 엔진 (1116): 여러 카테고리 × 일반/적응형 모드, 같은 히트맵으로 판정 + segmentation.

- WinCLIP 모델은 1개만 올리고 카테고리마다 text embedding만 바꿔 끼움 (winclip_model.use_object)
- 메모리 (datasets.json / wc_registry):
    general  : train 정상 전부, 읽기 전용 (저장된 기준·정규화 값 그대로, 검수 적재 금지)
    adaptive : seed(정상 30 + 결함 3)에서 시작, 검수할 때마다 갱신·저장
- 카테고리: wc_category (CLIP prototype 분류기 사본). unknown이면 호출하는 쪽에서 사용자에게 고르게 함
- segmentation: 판정 때 계산한 S_final map(Inspection.patch_map)을 그대로 사용 (다시 채점하지 않음)
    마스크 = bilinear 업샘플한 map > 픽셀 기준. 기본 기준 = 메모리의 정상 이미지(자기 빼고) map 최고점 P95
기존 wc_engine.Engine(단일 카테고리)은 기존 테스트용으로 그대로 둠.
"""
from __future__ import annotations

import os
import re
import shutil
import threading
from collections import OrderedDict
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

import wc_category
import wc_config as config
import wc_data as data
import wc_registry as reg
from scorer import GRID, AdaptiveScorer
from wc_engine import Inspection, region_name, upload_image_id
from winclip_model import WinCLIP, harmonic_aggregate
from scorer import Batch

MAX_LOADED = int(os.environ.get("WINCLIP_MAX_LOADED", "4"))  # GPU에 동시에 올려 둘 메모리 수 (오래 안 쓴 것부터 내림)
RED = np.array([227, 73, 72], dtype=np.float32)
EDGE = np.array([255, 30, 30], dtype=np.float32)


class Inspector:
    def __init__(self, ds: Optional[str] = None):
        self.ds = ds or reg.default_dataset()
        self.lock = threading.RLock()
        cats = reg.categories(self.ds)
        self.model = WinCLIP(object_name=reg.object_name(cats[0], self.ds))
        self._scorers: "OrderedDict[Tuple[str, str], AdaptiveScorer]" = OrderedDict()

    # ---- 메모리 ----
    def categories(self):
        return reg.categories(self.ds)

    def scorer(self, cat: str, mode: str) -> AdaptiveScorer:
        key = (cat, mode)
        with self.lock:
            if key in self._scorers:
                self._scorers.move_to_end(key)
                return self._scorers[key]
            size = reg.eval_size(cat, self.ds)
            if mode == "general":
                sc = AdaptiveScorer.load(reg.memory_dir(cat, "general", self.ds), eval_size=size, read_only=True)
            elif mode == "adaptive":
                d = reg.memory_dir(cat, "adaptive", self.ds)
                if not os.path.exists(os.path.join(d, "images.json")):
                    shutil.copytree(reg.memory_dir(cat, "seed", self.ds), d, dirs_exist_ok=True)
                sc = AdaptiveScorer.load(d, eval_size=size)
            else:
                raise ValueError(mode)
            self._scorers[key] = sc
            while len(self._scorers) > MAX_LOADED:
                self._scorers.popitem(last=False)
                torch.cuda.empty_cache()
            return sc

    def status(self, cat: str, mode: str) -> dict:
        sc = self.scorer(cat, mode)
        st, bank = sc.state, sc.bank
        return {"category": cat, "mode": mode, "n_normal": bank.count("normal"), "n_defect": bank.count("defect"),
                "lam": st.lam, "threshold": st.threshold, "pixel_threshold": st.pixel_threshold,
                "active": st.active, "history": [h for h in sc.history if h.get("active")]}

    def reset(self, cat: str, how: str = "seed"):
        """적응형 메모리만: seed로 되돌리기 / 비우기(zero-shot부터)."""
        with self.lock:
            d = reg.memory_dir(cat, "adaptive", self.ds)
            self._scorers.pop((cat, "adaptive"), None)
            if os.path.isdir(d):
                shutil.rmtree(d)
            if how == "empty":
                from memory_bank import MemoryBank
                sc = AdaptiveScorer(MemoryBank(), eval_size=reg.eval_size(cat, self.ds))
                sc.refresh()
                sc.save(d)
            self.scorer(cat, "adaptive")

    def demo_pool(self, cat: str):
        import json
        p = os.path.join(reg.memory_dir(cat, "seed", self.ds), "demo_pool.json")
        return json.load(open(p)) if os.path.exists(p) else []

    # ---- 판정 ----
    def classify(self, path: str) -> dict:
        return wc_category.predict(path, self.ds)

    @torch.no_grad()
    def featurize(self, image_id: str, path: str, cat: str) -> Batch:
        m = self.model
        m.use_object(reg.object_name(cat, self.ds))
        feats = m.encode_images(m.preprocess([data.load_image(path)]))
        text_map = {k: harmonic_aggregate(m.text_scores(feats.window_emb[k]), m.masks[k], m.grid).float().cpu()
                    for k in m.scales}
        levels = {lv: (feats.patch_emb if k is None else feats.window_emb[k]).half().cpu()
                  for lv, k in config.LEVELS.items()}
        return Batch([image_id], levels, text_map, m.text_scores(feats.image_emb).float().cpu())

    def inspect(self, path: str, cat: str, mode: str, image_id: Optional[str] = None,
                classification: Optional[dict] = None) -> Inspection:
        image_id = image_id or upload_image_id(path)
        with self.lock:
            sc = self.scorer(cat, mode)
            one = self.featurize(image_id, path, cat)
            scored = sc.score(one)
            st = sc.state
            score = float(scored["image_score"][0])
            pm = scored["final_map"][0].float().cpu().numpy()
        r, c = np.unravel_index(int(pm.argmax()), pm.shape)
        info = {"peak_region": region_name(r, c), "peak_rc": (int(r), int(c)), "in_memory": image_id in sc.bank,
                "classification": classification}
        return Inspection(image_id, path, one, scored, score, st.threshold, score > st.threshold, st.active,
                          st.lam, pm, None, info=info, category=cat, mode=mode,
                          pixel_threshold=st.pixel_threshold)

    def apply_review(self, ins: Inspection, is_defect: Optional[bool], source: str = "chat") -> dict:
        """적응형 검사만. is_defect=None이면 저장 안 함."""
        assert ins.mode == "adaptive", "일반 검사는 메모리를 바꾸지 않습니다"
        if ins.reviewed:
            return {"ok": False, "message": "이미 검수한 이미지입니다."}
        sc = self.scorer(ins.category, "adaptive")
        before = sc.state.threshold
        if is_defect is None:
            ins.reviewed = True
            return {"ok": True, "stored": None, "before": before, "after": before}
        with self.lock:
            if ins.image_id in sc.bank:
                ins.reviewed = True
                return {"ok": False, "message": "이미 메모리에 있는 이미지라 다시 저장하지 않았습니다."}
            record = {"pred": int(ins.is_defect), "review": 1 if is_defect == ins.is_defect else 2,
                      "score": ins.score, "threshold": ins.threshold, "image_path": ins.image_path,
                      "source": source, "category": ins.category}
            stored = sc.add_reviewed(ins.batch, is_defect=is_defect, record=record, scored=ins.scored)
            sc.save(reg.memory_dir(ins.category, "adaptive", self.ds))
            after = sc.state
        ins.reviewed = True
        return {"ok": True, "stored": "defect" if is_defect else "normal", "windows": stored,
                "before": before, "after": after.threshold, "pixel_before": ins.pixel_threshold,
                "pixel_after": after.pixel_threshold, "active": after.active,
                "n_normal": sc.bank.count("normal"), "n_defect": sc.bank.count("defect")}

    # ---- 결함 DB 저장 (기능 2·3) ----
    METHOD_NAMES = {1: "자동 (히트맵 상위)", 2: "후보 상자 선택", 3: "색칠", 4: "분할 결과 확인"}

    def category_dir(self, cat: str) -> str:
        """카테고리 단위 폴더 memories/{dataset}/{category}/ (적응형 메모리를 초기화해도 남음): defect_images/, annotations/
        (쓰는 파일이라 적응형 메모리와 같은 기준 폴더를 따름: 테스트·캡처 때는 WINCLIP_ADAPTIVE_ROOT 임시 폴더)"""
        return os.path.dirname(reg.memory_dir(cat, "adaptive", self.ds))

    @staticmethod
    def _safe(image_id: str) -> str:
        return re.sub(r"[^\w.-]+", "__", image_id)

    @staticmethod
    def cell_coverage(mask: np.ndarray, g: int = GRID) -> np.ndarray:
        """원본 해상도 마스크 → (g, g) 칸별 칠해진 비율 (분석의 GT 칸 판정과 같은 칸 경계)."""
        h, w = mask.shape
        ys = np.linspace(0, h, g + 1).astype(int)
        xs = np.linspace(0, w, g + 1).astype(int)
        return np.array([[mask[ys[r]:ys[r + 1], xs[c]:xs[c + 1]].mean() for c in range(g)] for r in range(g)])

    @staticmethod
    def paint_cells(cov: np.ndarray, frac: float = config.PAINT_CELL_FRACTION) -> np.ndarray:
        """겹침 기준 ①: 칸 면적의 frac 이상 칠해진 칸. 없으면 가장 많이 칠해진 칸 1개 (전혀 안 칠했으면 없음)."""
        cells = cov >= frac
        if not cells.any() and cov.max() > 0:
            cells = np.zeros_like(cells)
            cells[np.unravel_index(int(cov.argmax()), cov.shape)] = True
        return cells

    def save_defect(self, ins: Inspection, method: int, boxes: Optional[List[Tuple[int, int, int, int]]] = None,
                    paint_mask: Optional[np.ndarray] = None, extra: Optional[dict] = None) -> dict:
        """적응형 검사에서 결함으로 검수한 이미지를 결함 DB에 저장.

        method 1 자동   : 히트맵 상위 DEFECT_TOP_K(3) + 정상과 비슷한 window 제외 필터 (기존 방식)
        method 2 상자   : boxes = [(r0, c0, r1, c1) 칸 좌표, 끝 포함]. 상자에 닿는 window 중 히트맵 상위 DEFECT_TOP_K
                          ([]이면 결함 조각 없이 기록만)
        method 3 색칠   : paint_mask = 원본 해상도 bool. 겹침 기준 ① → 결함 칸에 닿는 window 중 히트맵 상위 PAINT_TOP_K
        method 4 분할 확인 (1206): 분할 모델 마스크를 검수자가 확인 → paint_mask로 넘겨 색칠(3)과 같은 규칙
        extra: 기록에 덧붙일 값 (예: 분할 확률 기준, 분할 결과와 합쳤는지)
        기록(log.json): 방식 번호·이름, 원본 사본 경로, 수준별 저장 window 번호와 칸 좌표, 상자 또는 마스크 경로, 겹침 기준값
        """
        assert ins.mode == "adaptive" and method in (1, 2, 3, 4)
        if ins.reviewed:
            return {"ok": False, "message": "이미 검수한 이미지입니다."}
        cat = ins.category
        sc = self.scorer(cat, "adaptive")
        before = sc.state.threshold
        cdir = self.category_dir(cat)
        with self.lock, torch.no_grad():
            if ins.image_id in sc.bank:
                ins.reviewed = True
                return {"ok": False, "message": "이미 메모리에 있는 이미지라 다시 저장하지 않았습니다."}
            os.makedirs(os.path.join(cdir, "defect_images"), exist_ok=True)
            ext = os.path.splitext(ins.image_path)[1] or ".png"
            copy = os.path.join(cdir, "defect_images", self._safe(ins.image_id) + ext)
            shutil.copy2(ins.image_path, copy)
            record = {"pred": int(ins.is_defect), "review": 1 if ins.is_defect else 2, "score": ins.score,
                      "threshold": ins.threshold, "image_path": ins.image_path, "category": cat,
                      "method": method, "method_name": self.METHOD_NAMES[method], "image_copy": copy,
                      "source": {1: "chat_auto", 2: "chat_human_check", 3: "paint", 4: "seg_confirm"}[method]}
            record.update(extra or {})
            feats = {lv: v[0] for lv, v in ins.batch.feats.items()}
            sc.bank.last_picked = {}
            if method == 1:
                record["rule"] = {"top_k": config.DEFECT_TOP_K, "filter_percentile": config.DEFECT_FILTER_PERCENTILE}
                stored = sc.add_reviewed(ins.batch, is_defect=True, record=record, scored=ins.scored)
            else:
                g = ins.patch_map.shape[0]
                if method == 2:
                    cells = np.zeros((g, g), bool)
                    for r0, c0, r1, c1 in boxes or []:
                        cells[r0:r1 + 1, c0:c1 + 1] = True
                    k = config.DEFECT_TOP_K
                    record["boxes"] = [list(map(int, b)) for b in boxes or []]
                    record["rule"] = {"top_k": k, "touch": "상자 칸에 닿는 window"}
                else:
                    os.makedirs(os.path.join(cdir, "annotations"), exist_ok=True)
                    mpath = os.path.join(cdir, "annotations", self._safe(ins.image_id) + ".png")
                    Image.fromarray((paint_mask.astype(np.uint8) * 255)).save(mpath)
                    cov = self.cell_coverage(paint_mask, g)
                    cells = self.paint_cells(cov)
                    k = config.PAINT_TOP_K
                    record["paint_mask"] = mpath
                    record["paint_area_pct"] = round(100 * float(paint_mask.mean()), 3)
                    record["defect_cells"] = [[int(r), int(c)] for r, c in zip(*np.nonzero(cells))]
                    record["rule"] = {"cell_fraction": config.PAINT_CELL_FRACTION, "top_k": k,
                                      "fallback": "가장 많이 칠해진 칸 1개", "touch": "결함 칸에 닿는 window"}
                mask = torch.from_numpy(cells.reshape(-1)).to(sc.bank.device)
                final = ins.scored["final_map"][0].flatten().to(sc.bank.device)
                cand = {}
                for lv, w in config.LEVELS.items():
                    s = final if w is None else final[sc.masks[lv]].mean(dim=1)
                    touch = mask if w is None else mask[sc.masks[lv]].any(dim=1)
                    cand[lv] = torch.where(touch, s, torch.full_like(s, -float("inf")))
                stored = sc.bank.add_defect(ins.image_id, feats, cand, k, record)
                sc._track_defect(stored)
                sc.refresh()
            # 저장 patch 위치: 수준별 window 번호와 그 window가 덮는 칸 (행, 열)
            pos = {}
            for lv, idx in sc.bank.last_picked.items():
                pos[lv] = [{"window": i, "cells": ([[i // GRID, i % GRID]] if lv not in sc.masks else
                                                   [[int(p) // GRID, int(p) % GRID] for p in sc.masks[lv][i].tolist()])}
                           for i in idx]
            entry = sc.bank.log[-1]
            assert entry["image_id"] == ins.image_id
            entry["stored_patches"] = pos
            entry["stored_counts"] = {lv: len(v) for lv, v in pos.items()}
            sc.save(reg.memory_dir(cat, "adaptive", self.ds))
            after = sc.state
        ins.reviewed = True
        return {"ok": True, "stored": "defect", "windows": stored, "before": before, "after": after.threshold,
                "pixel_before": ins.pixel_threshold, "pixel_after": after.pixel_threshold, "active": after.active,
                "n_normal": sc.bank.count("normal"), "n_defect": sc.bank.count("defect"), "method": method,
                "log": entry}

    # ---- 화면용 ----
    @staticmethod
    def side_by_side(path: str, patch_map: np.ndarray, width: int = 420) -> Image.Image:
        """원본 | heatmap 한 장 (패널 폭에 맞춤)."""
        half = width // 2
        a = Inspector._resized(path, half)
        b = Inspector.overlay(path, patch_map, width=half)
        out = Image.new("RGB", (half * 2 + 4, a.height), (255, 255, 255))
        out.paste(a, (0, 0))
        out.paste(b, (half + 4, 0))
        return out

    @staticmethod
    def _resized(path: str, width: int) -> Image.Image:
        img = data.load_image(path)
        return img.resize((width, int(img.height * width / img.width)))

    @staticmethod
    def _up(patch_map: np.ndarray, hw) -> np.ndarray:
        """winclip_model.upsample과 같은 bilinear (align_corners=False)."""
        m = torch.from_numpy(np.asarray(patch_map, dtype=np.float32))[None, None]
        return F.interpolate(m, size=hw, mode="bilinear", align_corners=False)[0, 0].numpy()

    @classmethod
    def overlay(cls, path: str, patch_map: np.ndarray, width: int = 640) -> Image.Image:
        """heatmap (wc_engine.Engine.overlay와 같은 그림): 상위 절반만 빨갛게."""
        img = cls._resized(path, width)
        v = cls._up(patch_map, (img.height, img.width))
        v = (v - v.min()) / (v.max() - v.min() + 1e-8)
        alpha = (np.clip((v - 0.5) / 0.5, 0, 1) * 0.85)[..., None]
        out = np.asarray(img, dtype=np.float32) * (1 - alpha) + RED * alpha
        return Image.fromarray(out.astype(np.uint8))

    @classmethod
    def segment(cls, path: str, patch_map: np.ndarray, threshold: float, alpha: float = 0.45,
                width: int = 420) -> Tuple[Image.Image, dict]:
        """원본 위에 붉은 마스크(투명도 alpha) + 경계선. 반환: (그림, {area_pct, regions: [(면적%, 위치)...]})"""
        img = cls._resized(path, width)
        h, w = img.height, img.width
        v = cls._up(patch_map, (h, w))
        mask = v > threshold
        base = np.asarray(img, dtype=np.float32)
        out = base.copy()
        out[mask] = base[mask] * (1 - alpha) + RED * alpha
        edge = mask & ~ndimage.binary_erosion(mask, iterations=2)
        out[edge] = EDGE
        lab, n = ndimage.label(mask)
        regions = []
        for k in range(1, n + 1):
            ys, xs = np.nonzero(lab == k)
            regions.append((100 * len(ys) / mask.size,
                            region_name(int(ys.mean() * 15 / h), int(xs.mean() * 15 / w))))
        regions.sort(key=lambda x: -x[0])
        return Image.fromarray(out.astype(np.uint8)), {"area_pct": 100 * mask.mean(), "regions": regions,
                                                       "map_min": float(v.min()), "map_max": float(v.max())}
