"""1단계: 학습 없이 GT로 segmentation 기준만 맞추기 (카테고리별).

입력: seg_gt_prep.py가 만든 outputs/seg_gt/maps/{cat}.pt (일반 메모리 히트맵, 15×15)
마스크 = 히트맵을 평가 해상도로 bilinear 업샘플 (앱 Inspector._up과 같음) 후 아래 규칙.

비교 방식
- now   : 지금 앱 방식. 히트맵 > pixel_threshold (정상 이미지 히트맵 최고점 P95)
- thr   : 기준값 하나만 GT로 다시 고름
- clean : 기준 2개(hysteresis: 강한 점 th가 있는 덩어리만, 덩어리는 tl까지 확장)
          + 너무 작은 조각 제거(min_area %) + 가장 강한 조각 K개만

데이터 (splits seed0, 기존 실험과 같은 분할)
- 맞추기(calib): 풀 결함 50장 + train 정상 100장(메모리에서 자기 빼고 채점한 히트맵)
- 평가(eval)    : held-out 결함 50장 + test 정상 100장   ← 기준을 고를 때 전혀 안 봄
목표 점수 = 0.5 × 결함 평균 Dice + 0.5 × 정상 중 아무것도 안 찍힌 비율

실행: python seg_gt_calib.py [카테고리 ...]   (CPU만 사용)
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

BASE = os.path.dirname(os.path.abspath(__file__))
MEM = os.environ.get("SEG_GT_MEMORY", "general")
SUF = "" if MEM == "general" else f"_{MEM}"
MAP_DIR = os.path.join(BASE, "outputs", "seg_gt", "maps" + SUF)
OUT_DIR = os.path.join(BASE, "outputs", "seg_gt", "calib" + SUF)
DATA_ROOT = "/opt/agentic-visual-inspection/external/VisA_pytorch/1cls"
CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2",
              "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]
N_CALIB_NORMAL = 100
TH_Q = np.concatenate([np.linspace(0.90, 0.99, 10), np.linspace(0.991, 0.9995, 10)])
TL_D = (0.0, 0.5, 1.0, 1.5, 2.0)      # tl = th - d × (히트맵 표준편차)
MIN_AREA = (0.0, 0.05, 0.2, 0.5)      # 이미지 면적 대비 %
TOP_K = (1, 2, 3, 99)


def split_path(cat):
    if cat == "capsules":
        return os.path.join(BASE, "outputs", "splits", "seed0.json")
    return os.path.join(BASE, "outputs", "by_category", cat, "splits", "seed0.json")


def load_gt(cat, iid, hw):
    _, state, stem = iid.split("/")
    p = os.path.join(DATA_ROOT, cat, "ground_truth", state, stem + ".png")
    m = Image.open(p).convert("L").resize((hw[1], hw[0]), Image.NEAREST)
    return np.asarray(m) > 127


def upsample(maps, hw):
    return F.interpolate(maps[:, None].float(), size=tuple(hw), mode="bilinear", align_corners=False)[:, 0].numpy()


def components(m, th, tl, gt):
    """tl 이상인 덩어리 중 최고점 ≥ th 인 것들: (면적, 최고점, GT 겹침) 배열."""
    lab, n = ndimage.label(m > tl)
    if n == 0:
        return np.zeros((0, 3))
    idx = np.arange(1, n + 1)
    area = ndimage.sum(np.ones_like(m), lab, idx)
    peak = ndimage.maximum(m, lab, idx)
    inter = ndimage.sum(gt, lab, idx) if gt is not None else np.zeros(n)
    keep = peak >= th
    return np.stack([area[keep], peak[keep], inter[keep]], axis=1)


def pick(comp, min_px, k):
    c = comp[comp[:, 0] >= min_px]
    if len(c) > k:
        c = c[np.argsort(-c[:, 1])[:k]]
    return c


def dice_of(c, gt_px):
    a, i = c[:, 0].sum(), c[:, 2].sum()
    return 2 * i / (a + gt_px) if (a + gt_px) > 0 else 1.0


def comps_all(maps, gts, labels, th, tl):
    return [components(m, th, tl, gt if y else None) for m, gt, y in zip(maps, gts, labels)]


def evaluate(maps, gts, labels, th, tl, min_area, k, comps=None):
    """반환: 결함 평균 Dice, 결함 IoU, 결함 이미지당 조각 수, 정상 깨끗한 비율, 정상 평균 면적%."""
    npx = maps.shape[1] * maps.shape[2]
    comps = comps if comps is not None else comps_all(maps, gts, labels, th, tl)
    d, iou, ncomp, clean, narea = [], [], [], [], []
    for comp, gt, y in zip(comps, gts, labels):
        c = pick(comp, min_area / 100 * npx, k)
        if y:
            g = gt.sum()
            d.append(dice_of(c, g))
            a, i = c[:, 0].sum(), c[:, 2].sum()
            iou.append(i / (a + g - i) if a + g - i > 0 else 1.0)
            ncomp.append(len(c))
        else:
            clean.append(len(c) == 0)
            narea.append(100 * c[:, 0].sum() / npx)
    return {"dice": float(np.mean(d)), "iou": float(np.mean(iou)), "n_comp": float(np.mean(ncomp)),
            "normal_clean": float(np.mean(clean)), "normal_area": float(np.mean(narea))}


def objective(r):
    return 0.5 * r["dice"] + 0.5 * r["normal_clean"]


def run(cat):
    d = torch.load(os.path.join(MAP_DIR, f"{cat}.pt"), weights_only=False)
    hw = d["eval_size"]
    idx = {iid: i for i, iid in enumerate(d["image_ids"])}
    split = json.load(open(split_path(cat)))
    pool_bad = [i for i in split["pool"] if i.startswith("test/bad") and i in idx]
    held_bad = [i for i in split["held_out"] if i.startswith("test/bad") and i in idx]
    held_good = [i for i in split["held_out"] if i.startswith("test/good")]
    rng = np.random.RandomState(0)
    train_good = [i for i in d["image_ids"] if i.startswith("train/good")]
    calib_good = list(rng.choice(train_good, N_CALIB_NORMAL, replace=False))

    def subset(ids):
        t = [idx[i] for i in ids]
        maps = upsample(d["final"][t], hw)
        gts = [load_gt(cat, i, hw) if i.startswith("test/bad") else None for i in ids]
        labels = [i.startswith("test/bad") for i in ids]
        verdict = (d["image_score"][t] > d["threshold"]).numpy()
        return maps, gts, labels, verdict

    cal = subset(pool_bad + calib_good)
    ev = subset(held_bad + held_good)
    std = float(cal[0].std())
    pthr = d["pixel_threshold"]

    best = {}
    # thr: 기준 하나 (tl = th, 면적/개수 제한 없음)
    ths = sorted(set(np.quantile(cal[0], TH_Q).tolist() + [pthr]))
    for name, dls, mas, ks in (("thr", [0.0], [0.0], [99]), ("clean", TL_D, MIN_AREA, TOP_K)):
        top = None
        for th, dl in itertools.product(ths, dls):
            comps = comps_all(cal[0], cal[1], cal[2], th, th - dl * std)
            for ma, k in itertools.product(mas, ks):
                r = evaluate(cal[0], cal[1], cal[2], th, th - dl * std, ma, k, comps=comps)
                if top is None or objective(r) > top[0]:
                    top = (objective(r), {"th": th, "tl": th - dl * std, "min_area": ma, "top_k": k})
        best[name] = top[1]
    best["now"] = {"th": pthr, "tl": pthr, "min_area": 0.0, "top_k": 99}

    rows = []
    for name in ("now", "thr", "clean"):
        p = best[name]
        r = evaluate(ev[0], ev[1], ev[2], p["th"], p["tl"], p["min_area"], p["top_k"])
        # 이미지 판정이 '정상'이면 마스크를 안 보여주는 경우의 정상 깨끗한 비율 (결함은 판정 결함일 때만 Dice)
        good_mask = ~np.array(ev[2])
        r["normal_clean_gated"] = float(np.mean([(not v) or ok for v, ok in zip(
            ev[3][good_mask], _clean_list(ev, p, good_mask))]))
        rows.append({"category": cat, "method": name, **{k: round(v, 4) for k, v in r.items()},
                     **{f"p_{k}": round(float(v), 4) for k, v in p.items()}})
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"{cat}.json"), "w") as f:
        json.dump({"category": cat, "params": best, "std": std, "eval": rows,
                   "image_threshold": d["threshold"]}, f, indent=1)
    print(f"[{cat}] " + " | ".join(f"{r['method']}: Dice {r['dice']:.3f} 조각 {r['n_comp']:.1f} "
                                   f"정상깨끗 {r['normal_clean']:.2f}" for r in rows), flush=True)
    return rows


def _clean_list(ev, p, good_mask):
    maps = ev[0][good_mask]
    npx = maps.shape[1] * maps.shape[2]
    return [len(pick(components(m, p["th"], p["tl"], None), p["min_area"] / 100 * npx, p["top_k"])) == 0
            for m in maps]


def main(cats):
    with Pool(len(cats)) as pool:
        rows = sum(pool.map(run, cats), [])
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    cols = ["dice", "iou", "n_comp", "normal_clean", "normal_clean_gated", "normal_area"]
    print(df.groupby("method")[cols].mean().reindex(["now", "thr", "clean"]).round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or CATEGORIES)
