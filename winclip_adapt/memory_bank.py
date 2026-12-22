"""Normal / Defect 메모리 뱅크. 기존 RAG(Chroma)와 별개로 torch .pt 파일에 저장합니다.

- feature 수준(small / mid / patch)별로 따로 저장하고, 같은 수준끼리만 검색합니다.
- feature마다 출처 이미지 번호를 같이 저장해서 "자기 이미지 빼고 검색"을 지원합니다.
- held-out 이미지는 넣을 수 없습니다 (forbidden_ids).
- 결함 Top-K 선택 기준 점수(정상 DB와 비슷한 window 제외 포함)는 scorer가 계산해서 넘깁니다.

저장 파일 (save_dir):
- normal_{level}.pt, defect_{level}.pt : {"feats": (M, D) fp16, "owner": (M,) 이미지 번호}
- images.json : 이미지 번호 → image_id, 종류(normal/defect)
- log.json    : 적재 이력 (이미지 경로, 판정, 검수 결과, 시점)
"""
from __future__ import annotations

import datetime
import json
import os
from typing import Dict, Iterable, List, Optional

import torch

import wc_config as config

KINDS = ("normal", "defect")


def image_levels(cache: dict, i: int) -> Dict[str, torch.Tensor]:
    """캐시의 i번째 이미지 → {level: (N, D)}."""
    out = {}
    for level, k in config.LEVELS.items():
        out[level] = cache["patch_emb"][i] if k is None else cache["window_emb"][k][i]
    return out


class MemoryBank:
    def __init__(self, forbidden_ids: Iterable[str] = (), device: str = config.MEMORY_DEVICE,
                 levels: Iterable[str] = tuple(config.LEVELS)):
        self.device = device
        self.levels = tuple(levels)
        self.forbidden = frozenset(forbidden_ids)
        self.images: List[dict] = []                 # 번호 → {"image_id", "kind"}
        self._index: Dict[str, int] = {}             # image_id → 번호
        self.log: List[dict] = []
        self._feats = {kind: {lv: [] for lv in self.levels} for kind in KINDS}   # CPU 사본 (저장용)
        self._owner = {kind: {lv: [] for lv in self.levels} for kind in KINDS}
        self._gpu: Dict = {}  # (kind, level) → {"feats", "owner", "n"} GPU 버퍼. 새 feature만 덧붙임

    # ---- 상태 ----
    def count(self, kind: Optional[str] = None) -> int:
        """적재된 이미지 수. kind=None이면 정상+결함 (λ의 n)."""
        return sum(1 for im in self.images if kind is None or im["kind"] == kind)

    def size(self, kind: str, level: str) -> int:
        return sum(t.shape[0] for t in self._feats[kind][level])

    def ids(self, kind: Optional[str] = None) -> List[str]:
        return [im["image_id"] for im in self.images if kind is None or im["kind"] == kind]

    def __contains__(self, image_id: str) -> bool:
        return image_id in self._index

    # ---- 추가 ----
    def _register(self, image_id: str, kind: str, feats: Dict[str, torch.Tensor], record: Optional[dict]):
        if image_id in self.forbidden:
            raise ValueError(f"held-out 이미지는 메모리에 넣을 수 없음: {image_id}")
        if image_id in self._index:
            raise ValueError(f"이미 적재된 이미지: {image_id} ({self.images[self._index[image_id]]['kind']})")
        missing = set(self.levels) - set(feats)
        if missing:
            raise ValueError(f"feature 수준 누락: {missing}")
        idx = len(self.images)
        self.images.append({"image_id": image_id, "kind": kind})
        self._index[image_id] = idx
        for lv in self.levels:
            f = feats[lv].detach().to("cpu", torch.float16)
            o = torch.full((f.shape[0],), idx, dtype=torch.long)
            self._feats[kind][lv].append(f)
            self._owner[kind][lv].append(o)
            self._append_gpu(kind, lv, f, o)
        entry = {"image_id": image_id, "stored_as": kind,
                 "time": datetime.datetime.now().isoformat(timespec="seconds")}
        entry.update(record or {})
        self.log.append(entry)

    def add_normal(self, image_id: str, feats: Dict[str, torch.Tensor], record: Optional[dict] = None):
        """정상 확정: 모든 window / patch feature 저장."""
        self._register(image_id, "normal", feats, record)

    def add_defect(self, image_id: str, feats: Dict[str, torch.Tensor], select_scores: Dict[str, torch.Tensor],
                   k: int, record: Optional[dict] = None):
        """결함 확정: 수준별로 select_scores 상위 k개만 저장. -inf 점수는 후보에서 제외."""
        picked = {}
        self.last_picked = {}  # 1116: 수준별로 실제 저장한 window 번호 (저장 기록용)
        for lv in self.levels:
            s = select_scores[lv].to(feats[lv].device)
            valid = torch.isfinite(s)
            order = torch.argsort(torch.where(valid, s, torch.full_like(s, -float("inf"))), descending=True)
            order = order[:min(k, int(valid.sum()))]
            picked[lv] = feats[lv][order]
            self.last_picked[lv] = [int(i) for i in order.cpu().tolist()]
        self._register(image_id, "defect", picked, record)
        return {lv: int(v.shape[0]) for lv, v in picked.items()}

    # ---- 검색 ----
    def _append_gpu(self, kind: str, level: str, f: torch.Tensor, o: torch.Tensor):
        """GPU 버퍼 끝에 덧붙임. 용량이 모자라면 두 배로 늘림 (매번 전체를 다시 복사하지 않음)."""
        if f.shape[0] == 0:
            return
        buf = self._gpu.get((kind, level))
        if buf is None:
            # 처음 크기: 한 장씩 넣을 때는 16장분 여유, 저장된 메모리를 통째로 불러올 때는 실제 크기 + 65,536칸
            # (1116 수정: 예전에는 항상 16배라 정상 900장 메모리를 불러오면 수준 하나에 5GB 넘게 잡았음)
            cap = max(min(f.shape[0] * 16, f.shape[0] + 65536), 1024)
            buf = {"feats": torch.empty(cap, f.shape[1], dtype=torch.float16, device=self.device),
                   "owner": torch.empty(cap, dtype=torch.long, device=self.device), "n": 0}
            self._gpu[(kind, level)] = buf
        n, m = buf["n"], f.shape[0]
        if n + m > buf["feats"].shape[0]:
            cap = max(2 * buf["feats"].shape[0], n + m)
            nf = torch.empty(cap, f.shape[1], dtype=torch.float16, device=self.device)
            no = torch.empty(cap, dtype=torch.long, device=self.device)
            nf[:n], no[:n] = buf["feats"][:n], buf["owner"][:n]
            buf["feats"], buf["owner"] = nf, no
        buf["feats"][n:n + m] = f.to(self.device, non_blocking=True)
        buf["owner"][n:n + m] = o.to(self.device, non_blocking=True)
        buf["n"] = n + m

    def _pack(self, kind: str, level: str):
        """(feats, owner) GPU view. 저장된 feature가 0개면 None."""
        buf = self._gpu.get((kind, level))
        if buf is None or buf["n"] == 0:
            return None
        return buf["feats"][:buf["n"]], buf["owner"][:buf["n"]]

    def packed(self, kind: str, level: str):
        """(feats (M, D), owner (M,)) GPU 텐서. 비어 있으면 None. 이미지 순서대로 이어 붙인 형태."""
        return self._pack(kind, level)

    @torch.no_grad()
    def nearest(self, kind: str, level: str, query: torch.Tensor,
                exclude_ids: Iterable[str] = (), query_owner: Optional[torch.Tensor] = None):
        """query (Q, D) 각각의 최근접 cosine 유사도와 출처 이미지 번호.

        반환: (sim (Q,), owner (Q,)) 또는 검색 대상이 없으면 None.
        exclude_ids: 모든 query에서 뺄 이미지 (자기 자신 빼고 채점할 때).
        query_owner: (Q,) query별로 뺄 이미지 번호 (-1이면 빼지 않음). 정상 전체를 한 번에
            자기 빼고 채점할 때 사용. 어떤 query의 후보가 하나도 없으면 그 query의 sim은 -inf.
        """
        packed = self._pack(kind, level)
        if packed is None:
            return None
        bank, owner = packed
        excl = [self._index[i] for i in exclude_ids if i in self._index]
        keep = None
        if excl:
            keep = ~torch.isin(owner, torch.tensor(excl, device=owner.device))
            if not bool(keep.any()):
                return None
        q = query.to(self.device, bank.dtype)
        qo = None if query_owner is None else query_owner.to(self.device)
        sims, owners = [], []
        for s in range(0, q.shape[0], config.SEARCH_CHUNK):
            sim = q[s:s + config.SEARCH_CHUNK] @ bank.T
            if keep is not None:
                sim = sim.masked_fill(~keep, -float("inf"))
            if qo is not None:
                sim = sim.masked_fill(qo[s:s + config.SEARCH_CHUNK, None] == owner[None, :], -float("inf"))
            best, arg = sim.max(dim=1)
            sims.append(best.float())
            owners.append(owner[arg])
        return torch.cat(sims), torch.cat(owners)

    def image_id_of(self, idx: int) -> str:
        return self.images[idx]["image_id"]

    # ---- 저장 / 불러오기 ----
    def save(self, save_dir: str = config.MEMORY_DIR):
        os.makedirs(save_dir, exist_ok=True)
        for kind in KINDS:
            for lv in self.levels:
                fs, ow = self._feats[kind][lv], self._owner[kind][lv]
                feats = torch.cat(fs) if fs else torch.empty(0, 0, dtype=torch.float16)
                owner = torch.cat(ow) if ow else torch.empty(0, dtype=torch.long)
                torch.save({"feats": feats, "owner": owner}, os.path.join(save_dir, f"{kind}_{lv}.pt"))
        with open(os.path.join(save_dir, "images.json"), "w") as f:
            json.dump({"levels": list(self.levels), "images": self.images}, f, ensure_ascii=False, indent=1)
        with open(os.path.join(save_dir, "log.json"), "w") as f:
            json.dump(self.log, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, save_dir: str = config.MEMORY_DIR, forbidden_ids: Iterable[str] = (),
             device: str = config.MEMORY_DEVICE) -> "MemoryBank":
        with open(os.path.join(save_dir, "images.json")) as f:
            meta = json.load(f)
        bank = cls(forbidden_ids=forbidden_ids, device=device, levels=meta["levels"])
        bank.images = meta["images"]
        bank._index = {im["image_id"]: i for i, im in enumerate(bank.images)}
        bad = bank.forbidden & set(bank._index)
        if bad:
            raise ValueError(f"저장된 메모리에 held-out 이미지가 있음: {sorted(bad)[:5]}")
        with open(os.path.join(save_dir, "log.json")) as f:
            bank.log = json.load(f)
        for kind in KINDS:
            for lv in bank.levels:
                d = torch.load(os.path.join(save_dir, f"{kind}_{lv}.pt"), map_location="cpu")
                if d["feats"].shape[0]:
                    bank._feats[kind][lv] = [d["feats"]]
                    bank._owner[kind][lv] = [d["owner"]]
                    bank._append_gpu(kind, lv, d["feats"], d["owner"])
        return bank
