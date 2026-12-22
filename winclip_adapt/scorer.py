"""S_text · S_visual · S_final · threshold.

판정 흐름 (AdaptiveScorer)
- 정상 이미지가 N_MIN장 미만: WinCLIP zero-shot 그대로, threshold = INIT_THRESHOLD
- 정상 이미지가 N_MIN장 이상:
    S_final map = λ·z(S_text map) + (1-λ)·z(S_visual map),  λ = 1 / (1 + n/k)
    image score = (z(이미지 전체 S_text) + max S_final map) / 2      (IMAGE_SCORE_MODE="mean")
    threshold   = 검수된 정상 이미지들을 "지금 메모리로, 자기 빼고" 채점한 점수의 p percentile
    z(·)        = 같은 정상 이미지들(자기 빼고 채점)의 평균·표준편차로 정규화

S_visual (window / patch 하나마다, 같은 수준끼리만 비교)
- 결함 DB가 비어 있음: (1 - c_N) / 2                       c_N = 최근접 정상 유사도
- 결함 DB가 있음:     softmax([c_N, c_D] / τ)[결함]         c_D = 최근접 결함 유사도
- window 점수 → patch 점수는 조화평균 집계 (WinCLIP 방식), 세 수준 map의 평균이 S_visual map

결함 확정 시 저장할 window (Top-K)
- 후보 점수 = window가 덮는 patch들의 S_final 평균
- 1 - c_N이 정상 window들(자기 빼고)의 DEFECT_FILTER_PERCENTILE보다 작으면 제외
  (정상 DB와 비슷한 조각은 결함 DB에 넣지 않음). 정상이 N_MIN장 미만이면 필터 없음.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

import wc_config as config
from memory_bank import MemoryBank
from winclip_model import harmonic_aggregate, make_window_masks, upsample

GRID = config.IMAGE_SIZE // 16
WINDOW_LEVELS = {lv: k for lv, k in config.LEVELS.items() if k is not None}


@dataclass
class Batch:
    """이미지 묶음의 캐시된 값. feats: {level: (B, N, D)}, text_map: {k: (B, g, g)}."""
    image_ids: List[str]
    feats: Dict[str, torch.Tensor]
    text_map: Dict[int, torch.Tensor]
    global_text: torch.Tensor

    def __len__(self):
        return len(self.image_ids)

    def one(self, j: int) -> "Batch":
        return Batch([self.image_ids[j]], {lv: v[j:j + 1] for lv, v in self.feats.items()},
                     {k: v[j:j + 1] for k, v in self.text_map.items()}, self.global_text[j:j + 1])


def batch_from_cache(cache: dict, idx: Sequence[int]) -> Batch:
    idx = list(idx)
    t = torch.tensor(idx, dtype=torch.long)
    feats = {lv: (cache["patch_emb"] if k is None else cache["window_emb"][k])[t]
             for lv, k in config.LEVELS.items()}
    return Batch([cache["image_ids"][i] for i in idx], feats,
                 {k: v[t] for k, v in cache["text_map"].items()}, cache["global_text"][t])


def zero_shot_map(text_map: Dict[int, torch.Tensor], global_text: torch.Tensor) -> torch.Tensor:
    """WinCLIP zero-shot patch map: [전체, small, mid]의 조화평균. (B, g, g)"""
    g = next(iter(text_map.values())).shape[-1]
    stack = [global_text.view(-1, 1, 1).expand(-1, g, g)] + [text_map[k] for k in sorted(text_map)]
    return len(stack) / (1.0 / torch.stack(stack).clamp_min(1e-6)).sum(dim=0)


def map_max(patch_map: torch.Tensor, size=None, chunk: int = 64) -> torch.Tensor:
    """(B,g,g) map을 평가 해상도로 bilinear 업샘플한 뒤 이미지별 최댓값 (B,). 많은 장이면 나눠서 계산."""
    size = size or config.EVAL_MASK_SIZE
    pm = patch_map.float()
    return torch.cat([upsample(pm[i:i + chunk], size).flatten(1).amax(dim=1) for i in range(0, pm.shape[0], chunk)])


def image_score_from_map(global_part: torch.Tensor, patch_map: torch.Tensor,
                         mode: str = config.IMAGE_SCORE_MODE, size=None) -> torch.Tensor:
    """map을 평가 해상도로 올린 뒤 최댓값 사용 (1단계와 같은 방식). size: 카테고리 평가 해상도 (없으면 config 값)."""
    m = map_max(patch_map, size)
    if mode == "map_max":
        return m
    if mode == "global":
        return global_part
    if mode == "mean":
        return (global_part + m) / 2
    raise ValueError(mode)


def _z(x: torch.Tensor, stat) -> torch.Tensor:
    mean, std = stat
    return (x - mean) / max(std, 1e-6)


@dataclass
class State:
    active: bool = False
    lam: float = 1.0
    threshold: float = config.INIT_THRESHOLD
    stats: Dict[str, tuple] = field(default_factory=dict)        # text / visual / global: (mean, std)
    filter_q: Dict[str, float] = field(default_factory=dict)     # level → 정상 window 1-c_N percentile
    normal_scores: Dict[str, float] = field(default_factory=dict)  # 정상 image_id → 자기 빼고 채점한 점수
    # segmentation 픽셀 기준: 검수된 정상 이미지(자기 빼고) S_final map을 평가 해상도로 올린 최댓값의 p percentile
    # (분석 Step 8의 안 B p95). 마스크 = 업샘플한 S_final map > pixel_threshold
    pixel_threshold: float = float("nan")


class AdaptiveScorer:
    def __init__(self, bank: MemoryBank, eval_size=None):
        self.bank = bank
        self.eval_size = tuple(eval_size) if eval_size else tuple(config.EVAL_MASK_SIZE)  # 카테고리 평가 해상도
        self.read_only = False  # True면 검수 적재 금지 (일반 검사: 메모리를 읽기만 함)
        self.masks = {lv: make_window_masks(GRID, k).to(bank.device) for lv, k in WINDOW_LEVELS.items()}
        self.text_store: Dict[str, dict] = {}   # 정상 image_id → {"text_map", "global_text"} (자기 빼고 채점용)
        self.state = State()
        self.history: List[dict] = []
        # 정상 window마다 "자기 빼고" 최근접 정상 / 결함 유사도. 정상 DB(packed) 순서와 같음.
        # 새 이미지가 들어올 때 그 이미지와의 비교만 계산해서 갱신 (매번 전체를 다시 비교하지 않음).
        self._loo_cn: Dict[str, torch.Tensor] = {}
        self._loo_cd: Dict[str, torch.Tensor] = {}

    # ---- λ ----
    def lam(self) -> float:
        return 1.0 / (1.0 + self.bank.count() / config.LAMBDA_K)

    # ---- S_visual ----
    @staticmethod
    def _level_score(c_n: torch.Tensor, c_d: Optional[torch.Tensor]) -> torch.Tensor:
        if c_d is None:  # 이 수준의 결함 DB가 비어 있음
            return (1.0 - c_n) / 2.0
        if config.VISUAL_MODE == "additive":
            return ((1.0 - c_n) + config.DEFECT_BONUS_WEIGHT * (c_d - c_n).clamp_min(0)) / 2.0
        return torch.sigmoid((c_d - c_n) / config.VISUAL_TEMPERATURE)

    def _maps(self, s_by_level: Dict[str, torch.Tensor]) -> torch.Tensor:
        """{level: (B, N)} → 수준별 patch map 평균 (B, g, g)."""
        maps = []
        for lv, s in s_by_level.items():
            if lv in self.masks:
                maps.append(harmonic_aggregate(s, self.masks[lv], GRID))
            else:
                maps.append(s.view(s.shape[0], GRID, GRID))
        return torch.stack(maps).mean(dim=0)

    @torch.no_grad()
    def visual(self, feats: Dict[str, torch.Tensor], query_owner: Optional[torch.Tensor] = None):
        """feats {level: (B, N, D)} → (S_visual map (B,g,g), {level: c_N (B, N)}).

        query_owner: (B,) 이미지별로 정상 DB 검색에서 뺄 이미지 번호 (-1 = 빼지 않음).
        """
        s_all, c_n_all = {}, {}
        for lv, f in feats.items():
            b, n, d = f.shape
            q = f.reshape(b * n, d)
            qo = None if query_owner is None else query_owner.to(self.bank.device).repeat_interleave(n)
            r_n = self.bank.nearest("normal", lv, q, query_owner=qo)
            if r_n is None:
                raise RuntimeError("정상 DB가 비어 있으면 S_visual을 계산하지 않습니다 (zero-shot 사용)")
            r_d = self.bank.nearest("defect", lv, q)
            c_n = r_n[0]
            s_all[lv] = self._level_score(c_n, None if r_d is None else r_d[0]).view(b, n)
            c_n_all[lv] = c_n.view(b, n)
        return self._maps(s_all), c_n_all

    # ---- 자기 빼고 유사도 (증분 갱신) ----
    @torch.no_grad()
    def _track_normal(self):
        """정상 이미지를 bank에 넣은 직후 호출. 새 이미지 = 정상 DB의 마지막 window들."""
        dev = self.bank.device
        for lv in config.LEVELS:
            allf, _ = self.bank.packed("normal", lv)
            n_new = allf.shape[0] - (self._loo_cn[lv].shape[0] if lv in self._loo_cn else 0)
            old, f = allf[:-n_new], allf[-n_new:]
            if old.shape[0] == 0:
                cn_new = torch.full((n_new,), -float("inf"), device=dev)
            else:
                sim = (old @ f.T).float()                       # (기존 정상 window, 새 window)
                self._loo_cn[lv] = torch.maximum(self._loo_cn[lv], sim.max(dim=1).values)
                cn_new = sim.max(dim=0).values
            r_d = self.bank.nearest("defect", lv, f)
            cd_new = torch.full_like(cn_new, -float("inf")) if r_d is None else r_d[0]
            first = old.shape[0] == 0
            self._loo_cn[lv] = cn_new if first else torch.cat([self._loo_cn[lv], cn_new])
            self._loo_cd[lv] = cd_new if first else torch.cat([self._loo_cd[lv], cd_new])

    @torch.no_grad()
    def _track_defect(self, stored: Dict[str, int]):
        """결함 window를 bank에 넣은 직후 호출. 정상 window들의 최근접 결함 유사도 갱신."""
        for lv, m in stored.items():
            p = self.bank.packed("normal", lv)
            if m == 0 or p is None:
                continue
            new_d = self.bank.packed("defect", lv)[0][-m:]
            self._loo_cd[lv] = torch.maximum(self._loo_cd[lv], (p[0] @ new_d.T).float().max(dim=1).values)

    @torch.no_grad()
    def rebuild_loo(self):
        """증분 값 없이 처음부터 계산 (불러오기 직후, 검증용)."""
        self._loo_cn, self._loo_cd = {}, {}
        n_normal = self.bank.count("normal")
        if n_normal == 0:
            return
        for lv in config.LEVELS:
            f, o = self.bank.packed("normal", lv)
            r_n = self.bank.nearest("normal", lv, f, query_owner=o)
            r_d = self.bank.nearest("defect", lv, f)
            self._loo_cn[lv] = r_n[0]
            self._loo_cd[lv] = torch.full_like(r_n[0], -float("inf")) if r_d is None else r_d[0]

    # ---- 채점 ----
    @torch.no_grad()
    def score(self, batch: Batch, query_owner: Optional[torch.Tensor] = None) -> dict:
        """반환: final_map (B,g,g), image_score (B,), text_map, visual_map, c_n, lam, active."""
        dev = self.bank.device
        text_map = {k: v.to(dev) for k, v in batch.text_map.items()}
        glob = batch.global_text.to(dev)
        zs = zero_shot_map(text_map, glob)
        st = self.state
        if not st.active:
            return {"final_map": zs, "image_score": image_score_from_map(glob, zs, size=self.eval_size),
                    "text_map": zs, "visual_map": None, "c_n": None, "lam": 1.0, "active": False}
        vis, c_n = self.visual(batch.feats, query_owner)
        final = st.lam * _z(zs, st.stats["text"]) + (1 - st.lam) * _z(vis, st.stats["visual"])
        img = image_score_from_map(_z(glob, st.stats["global"]), final, size=self.eval_size)
        return {"final_map": final, "image_score": img, "text_map": zs, "visual_map": vis,
                "c_n": c_n, "lam": st.lam, "active": True}

    def decide(self, image_score: torch.Tensor) -> torch.Tensor:
        """True = 결함."""
        return image_score > self.state.threshold

    # ---- threshold / 정규화 갱신 (정상 전체를 지금 메모리로 자기 빼고 다시 채점) ----
    @torch.no_grad()
    def refresh(self):
        n_normal = self.bank.count("normal")
        st = State(lam=self.lam())
        if n_normal < config.N_MIN:
            self.state = st
            self._log_history()
            return
        ids = self.bank.ids("normal")
        dev = self.bank.device
        s_all, c_n = {}, {}
        for lv in config.LEVELS:
            cn = self._loo_cn[lv].view(n_normal, -1)
            has_defect = self.bank.packed("defect", lv) is not None
            s_all[lv] = self._level_score(cn, self._loo_cd[lv].view(n_normal, -1) if has_defect else None)
            c_n[lv] = cn
        vis = self._maps(s_all)
        text_map = {k: torch.stack([self.text_store[i]["text_map"][k] for i in ids]).to(dev)
                    for k in config.WINDOW_SCALES}
        glob = torch.tensor([self.text_store[i]["global_text"] for i in ids], device=dev)
        zs = zero_shot_map(text_map, glob)
        if config.NORMALIZATION_MODE == "frozen" and self.state.active:
            st.stats = self.state.stats
        else:
            st.stats = {"text": (zs.mean().item(), zs.std().item()),
                        "visual": (vis.mean().item(), vis.std().item()),
                        "global": (glob.mean().item(), glob.std().item())}
        final = st.lam * _z(zs, st.stats["text"]) + (1 - st.lam) * _z(vis, st.stats["visual"])
        scores = image_score_from_map(_z(glob, st.stats["global"]), final, size=self.eval_size)
        st.pixel_threshold = float(np.percentile(map_max(final, self.eval_size).cpu().numpy(),
                                                 config.PIXEL_THRESHOLD_PERCENTILE))
        st.filter_q = {lv: float(np.percentile((1 - c).float().cpu().numpy(), config.DEFECT_FILTER_PERCENTILE))
                       for lv, c in c_n.items()}
        st.normal_scores = dict(zip(ids, scores.cpu().tolist()))
        st.threshold = float(np.percentile(scores.cpu().numpy(), config.THRESHOLD_PERCENTILE))
        st.active = True
        self.state = st
        self._log_history()

    def _log_history(self):
        st = self.state
        self.history.append({"n_normal": self.bank.count("normal"), "n_defect": self.bank.count("defect"),
                             "active": st.active, "lam": st.lam, "threshold": st.threshold})

    # ---- 검수 결과 적재 ----
    @torch.no_grad()
    def add_reviewed(self, one: Batch, is_defect: bool, record: Optional[dict] = None,
                     scored: Optional[dict] = None) -> dict:
        """검수로 확정된 이미지 한 장 적재 후 threshold 갱신.

        scored: 이 이미지를 적재 전에 채점한 결과 (없으면 지금 채점). 결함 Top-K 선택에 사용.
        반환: 결함이면 수준별 저장 window 수.
        """
        assert len(one) == 1
        if self.read_only:
            raise RuntimeError("읽기 전용 메모리(일반 검사)에는 검수 결과를 넣지 않습니다")
        image_id = one.image_ids[0]
        feats = {lv: v[0] for lv, v in one.feats.items()}
        stored = {}
        if not is_defect:
            self.bank.add_normal(image_id, feats, record)
            self._track_normal()
            self.text_store[image_id] = {"text_map": {k: v[0].cpu() for k, v in one.text_map.items()},
                                         "global_text": float(one.global_text[0])}
        elif config.USE_DEFECT_DB:
            scored = scored or self.score(one)
            stored = self.bank.add_defect(image_id, feats, self.defect_candidates(scored),
                                          config.DEFECT_TOP_K, record)
            self._track_defect(stored)
        else:  # 진단용: 결함은 기록만
            stored = {lv: 0 for lv in config.LEVELS}
        self.refresh()
        return stored

    def defect_candidates(self, scored: dict) -> Dict[str, torch.Tensor]:
        """수준별 Top-K 후보 점수. 정상 DB와 비슷한 window는 -inf (제외)."""
        final = scored["final_map"][0].flatten()
        out = {}
        for lv, k in config.LEVELS.items():
            s = final if k is None else final[self.masks[lv]].mean(dim=1)
            if scored["active"]:
                dist = 1 - scored["c_n"][lv][0]
                s = torch.where(dist > self.state.filter_q[lv], s, torch.full_like(s, -float("inf")))
            out[lv] = s
        return out

    # ---- 저장 / 불러오기 ----
    def save(self, save_dir: str = config.MEMORY_DIR):
        self.bank.save(save_dir)
        torch.save(self.text_store, os.path.join(save_dir, "text_store.pt"))
        st = self.state
        with open(os.path.join(save_dir, "normal_scores.json"), "w") as f:
            json.dump({"threshold": st.threshold, "active": st.active, "lam": st.lam,
                       "percentile": config.THRESHOLD_PERCENTILE, "stats": st.stats,
                       "filter_q": st.filter_q, "normal_scores": st.normal_scores,
                       "pixel_threshold": st.pixel_threshold,
                       "pixel_percentile": config.PIXEL_THRESHOLD_PERCENTILE,
                       "eval_size": list(self.eval_size),
                       "history": self.history}, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, save_dir: str = config.MEMORY_DIR, forbidden_ids=(), eval_size=None,
             read_only: bool = False) -> "AdaptiveScorer":
        """read_only=True: 저장된 기준·정규화 값을 그대로 쓰고 자기 빼고 재계산(rebuild_loo·refresh)을 하지 않음.
        (일반 검사용. 메모리가 크면 재계산이 수십 초 걸리고, 읽기만 하므로 저장값과 결과가 같음)"""
        with open(os.path.join(save_dir, "normal_scores.json")) as f:
            saved = json.load(f)
        sc = cls(MemoryBank.load(save_dir, forbidden_ids=forbidden_ids), eval_size=eval_size or saved.get("eval_size"))
        sc.text_store = torch.load(os.path.join(save_dir, "text_store.pt"), map_location="cpu")
        sc.history = saved.get("history", [])
        if read_only and saved.get("active") and np.isfinite(saved.get("pixel_threshold", float("nan"))):
            sc.state = State(active=True, lam=saved["lam"], threshold=saved["threshold"],
                             stats={k: tuple(v) for k, v in saved["stats"].items()}, filter_q=saved["filter_q"],
                             normal_scores=saved["normal_scores"], pixel_threshold=saved["pixel_threshold"])
            assert abs(sc.state.lam - sc.lam()) < 1e-9, "저장된 λ와 메모리 장수가 맞지 않음"
        else:
            sc.rebuild_loo()
            sc.refresh()
        sc.read_only = read_only
        return sc
