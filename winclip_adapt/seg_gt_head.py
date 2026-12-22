"""2단계: GT 마스크로 카테고리별 작은 segmentation 모델(head) 학습.

입력 (15×15 칸마다, 앱 Inspection에 이미 있는 값만 사용)
- WinCLIP patch feature 896차원 (Inspection.batch.feats["patch"])
- 히트맵 3장: S_final, S_text(zero-shot), S_visual   (variant "map"/"feat"으로 일부만 쓰는 비교도 함)
출력: 칸마다 결함 logit → bilinear 업샘플 → 확률 > t 인 픽셀 = 마스크 (+ min_area 미만 조각 제거)

데이터 (splits seed0, 1단계와 같음)
- 학습: 풀 결함 50장 중 40장 + train 정상 (val에 쓴 50장 제외)
- val : 풀 결함 나머지 10장 + train 정상 50장 → 에폭·확률 기준 t·min_area 선택
- 평가: held-out 결함 50장 + test 정상 100장 (학습·선택에 전혀 안 씀)
히트맵은 general 메모리와 seed(적응형 시작) 메모리 것을 무작위로 섞어 학습 → 두 모드 모두에서 쓰도록.

저장: outputs/seg_gt/heads/{cat}_{variant}.pt (state_dict + 정규화 값 + t + min_area)
실행: WINCLIP_CATEGORY=candle CUDA_VISIBLE_DEVICES=0 WINCLIP_DEVICE=cuda:0 python seg_gt_head.py [variant ...]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import wc_config as config
from extract_cache import load_cache
from seg_gt_calib import MIN_AREA, components, load_gt, pick, split_path
from simulate import merge_caches

BASE = config.BASE_DIR
OUT = os.path.join(BASE, "outputs", "seg_gt")
GRID = 15
TARGET = 60            # 학습 손실 계산 해상도 (60×60)
EPOCHS = 300
EVAL_EVERY = 10
N_VAL_DEFECT, N_VAL_NORMAL = 10, 50
NORMALS_PER_EPOCH = 80
T_GRID = np.round(np.arange(0.1, 0.95, 0.05), 2)
T_COARSE = np.round(np.arange(0.1, 0.95, 0.1), 2)
MAP_KEYS = ("final", "text", "visual")
VARIANTS = {"full": (True, True), "map": (False, True), "feat": (True, False)}   # (feature 사용, 히트맵 사용)


class SegHead(nn.Module):
    def __init__(self, feat_dim: int, use_feat: bool, use_map: bool, hidden: int = 64, p_drop: float = 0.2):
        super().__init__()
        self.use_feat, self.use_map = use_feat, use_map
        c = 0
        if use_feat:
            self.reduce = nn.Sequential(nn.Dropout2d(p_drop), nn.Conv2d(feat_dim, hidden, 1), nn.GELU())
            c += hidden
        if use_map:
            c += len(MAP_KEYS)
        self.body = nn.Sequential(
            nn.Conv2d(c, hidden, 3, padding=1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.GELU(),
            nn.Conv2d(hidden, 1, 1))

    def forward(self, feat, maps):
        """feat (B, D, 15, 15), maps (B, 3, 15, 15) → logit (B, 1, 15, 15)"""
        x = []
        if self.use_feat:
            x.append(self.reduce(feat))
        if self.use_map:
            x.append(maps)
        return self.body(torch.cat(x, 1))


def predict_prob(model, feat, maps, hw):
    with torch.no_grad():
        return torch.sigmoid(F.interpolate(model(feat, maps), size=tuple(hw), mode="bilinear",
                                           align_corners=False))[:, 0].cpu().numpy()


def mask_stats(probs, gts, labels, t, min_area):
    npx = probs.shape[1] * probs.shape[2]
    d, iou, ncomp, clean = [], [], [], []
    for p, gt, y in zip(probs, gts, labels):
        c = pick(components(p, t, t, gt if y else None), min_area / 100 * npx, 99)
        if y:
            g, a, i = gt.sum(), c[:, 0].sum(), c[:, 2].sum()
            d.append(2 * i / (a + g) if a + g else 1.0)
            iou.append(i / (a + g - i) if a + g - i else 1.0)
            ncomp.append(len(c))
        else:
            clean.append(len(c) == 0)
    return {"dice": float(np.mean(d)), "iou": float(np.mean(iou)), "n_comp": float(np.mean(ncomp)),
            "normal_clean": float(np.mean(clean))}


def objective(r):
    return 0.5 * r["dice"] + 0.5 * r["normal_clean"]


class Data:
    def __init__(self, cat):
        self.cat = cat
        cache = merge_caches(load_cache("train"), load_cache("test"))
        self.cidx = {iid: i for i, iid in enumerate(cache["image_ids"])}
        self.feat = cache["patch_emb"]                                   # (N, 225, D) fp16
        self.maps = {}
        for mem, sub in (("general", "maps"), ("seed", "maps_seed")):
            d = torch.load(os.path.join(OUT, sub, f"{cat}.pt"), weights_only=False)
            self.maps[mem] = {"idx": {iid: i for i, iid in enumerate(d["image_ids"])},
                              "m": torch.stack([d[k] for k in MAP_KEYS], 1).float()}   # (N, 3, 15, 15)
            self.hw = d["eval_size"]
        split = json.load(open(split_path(cat)))
        both = set(self.maps["general"]["idx"]) & set(self.maps["seed"]["idx"])
        pool_bad = [i for i in split["pool"] if i.startswith("test/bad") and i in both]
        rng = np.random.RandomState(0)
        rng.shuffle(pool_bad)
        train_good = sorted(i for i in both if i.startswith("train/good"))
        rng.shuffle(train_good)
        self.val = pool_bad[:N_VAL_DEFECT] + train_good[:N_VAL_NORMAL]
        self.train_bad, self.train_good = pool_bad[N_VAL_DEFECT:], train_good[N_VAL_NORMAL:]
        self.test = [i for i in split["held_out"] if i in both]
        # feature 정규화: 학습 정상 이미지의 차원별 평균·표준편차
        f = self.feat[[self.cidx[i] for i in self.train_good[:200]]].float().reshape(-1, self.feat.shape[-1])
        self.f_mean, self.f_std = f.mean(0), f.std(0) + 1e-4
        self.gt60 = {i: self._gt(i, (TARGET, TARGET)) for i in self.train_bad}
        self.gt_eval = {i: load_gt(cat, i, self.hw) for i in self.val + self.test if i.startswith("test/bad")}

    def _gt(self, iid, hw):
        # 원본 GT를 평가 해상도로 읽고 영역 평균으로 줄여 부드러운 목표값 (0~1)
        g = torch.from_numpy(load_gt(self.cat, iid, self.hw).astype(np.float32))[None, None]
        return F.adaptive_avg_pool2d(g, hw)[0, 0]

    def feats(self, ids, dev):
        f = self.feat[[self.cidx[i] for i in ids]].float()
        f = (f - self.f_mean) / self.f_std
        return f.transpose(1, 2).reshape(len(ids), -1, GRID, GRID).to(dev)

    def map_of(self, ids, mem, dev):
        m = self.maps[mem]
        return m["m"][[m["idx"][i] for i in ids]].to(dev)


def augment(feat, maps, tgt, gen):
    k = int(torch.randint(0, 4, (1,), generator=gen))
    flip = bool(torch.randint(0, 2, (1,), generator=gen))
    out = []
    for x in (feat, maps, tgt):
        x = torch.rot90(x, k, dims=(-2, -1))
        out.append(torch.flip(x, dims=(-1,)) if flip else x)
    return out


def train_one(data: Data, variant: str, dev: str, seed: int = 0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    use_feat, use_map = VARIANTS[variant]
    model = SegHead(data.feat.shape[-1], use_feat, use_map).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    val_labels = [i.startswith("test/bad") for i in data.val]
    val_gts = [data.gt_eval.get(i) for i in data.val]
    vf = data.feats(data.val, dev)
    best = (-1, None, None)
    for ep in range(1, EPOCHS + 1):
        model.train()
        goods = [data.train_good[j] for j in torch.randperm(len(data.train_good), generator=gen)[:NORMALS_PER_EPOCH]]
        ids = data.train_bad + goods
        order = torch.randperm(len(ids), generator=gen)
        for s in range(0, len(ids), 16):
            b = [ids[j] for j in order[s:s + 16]]
            mem = "general" if torch.rand(1, generator=gen) < 0.5 else "seed"
            f, m = data.feats(b, dev), data.map_of(b, mem, dev)
            tgt = torch.stack([data.gt60[i] if i in data.gt60 else torch.zeros(TARGET, TARGET) for i in b])[:, None].to(dev)
            f, m, tgt = augment(f, m, tgt, gen)
            logit = F.interpolate(model(f, m), size=(TARGET, TARGET), mode="bilinear", align_corners=False)
            p = torch.sigmoid(logit)
            bce = F.binary_cross_entropy_with_logits(logit, tgt)
            inter = (p * tgt).sum((1, 2, 3))
            dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + tgt.sum((1, 2, 3)) + 1)
            loss = bce + dice.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if ep % EVAL_EVERY == 0:
            model.eval()
            sc, _ = select(model, data, vf, val_gts, val_labels, dev, T_COARSE, (0.0,))
            if sc > best[0]:
                best = (sc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
    model.load_state_dict(best[1])
    model.eval()
    sc, (t, ma) = select(model, data, vf, val_gts, val_labels, dev, T_GRID, MIN_AREA)
    return model, {"epoch": best[2], "t": float(t), "min_area": float(ma)}, sc


def select(model, data, vf, val_gts, val_labels, dev, ts, mas):
    """val(general·seed 히트맵 평균)에서 목표 점수가 가장 높은 (t, min_area)."""
    scores = []
    for mem in ("general", "seed"):
        probs = predict_prob(model, vf, data.map_of(data.val, mem, dev), data.hw)
        scores.append({(t, ma): objective(mask_stats(probs, val_gts, val_labels, t, ma)) for t in ts for ma in mas})
    avg = {k: (scores[0][k] + scores[1][k]) / 2 for k in scores[0]}
    key = max(avg, key=avg.get)
    return avg[key], key


def main(variants):
    cat = config.CATEGORY
    dev = config.DEVICE
    t0 = time.time()
    data = Data(cat)
    os.makedirs(os.path.join(OUT, "heads"), exist_ok=True)
    rows = []
    test_labels = [i.startswith("test/bad") for i in data.test]
    test_gts = [data.gt_eval.get(i) for i in data.test]
    tf = data.feats(data.test, dev)
    for variant in variants:
        model, sel, val_score = train_one(data, variant, dev)
        for mem in ("general", "seed"):
            probs = predict_prob(model, tf, data.map_of(data.test, mem, dev), data.hw)
            r = mask_stats(probs, test_gts, test_labels, sel["t"], sel["min_area"])
            rows.append({"category": cat, "variant": variant, "memory": mem, **{k: round(v, 4) for k, v in r.items()},
                         **sel, "val_obj": round(val_score, 4)})
        torch.save({"state_dict": model.state_dict(), "variant": variant, "feat_dim": data.feat.shape[-1],
                    "use_feat": VARIANTS[variant][0], "use_map": VARIANTS[variant][1], "map_keys": MAP_KEYS,
                    "f_mean": data.f_mean, "f_std": data.f_std, "t": sel["t"], "min_area": sel["min_area"],
                    "epoch": sel["epoch"], "category": cat, "train_defects": data.train_bad,
                    "val_ids": data.val}, os.path.join(OUT, "heads", f"{cat}_{variant}.pt"))
        print(f"[{cat} {variant}] ep {sel['epoch']} t {sel['t']} min_area {sel['min_area']} | " +
              " | ".join(f"{r['memory']}: Dice {r['dice']:.3f} 조각 {r['n_comp']:.1f} 정상깨끗 {r['normal_clean']:.2f}"
                         for r in rows[-2:]) + f" ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.join(OUT, "head_eval"), exist_ok=True)
    with open(os.path.join(OUT, "head_eval", f"{cat}.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:] or list(VARIANTS))
