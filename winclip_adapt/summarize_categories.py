"""VisA 전 카테고리 결과 요약 (seed 5개 평균, 풀 끝 시점 held-out).

표 1. Threshold 방식 비교 (가산점 ×8): 과검출률(정상 오탐률)과 seed 간 threshold 편차
  - 고정: 정상 10장이 모여 처음 계산된 threshold를 끝까지 사용 (plot_threshold_compare.py의 고정 B와 같은 계산)
  - Adaptive: 매 적재마다 갱신 (최종안)
표 2. 결함 가산점 배율별 image AUROC (×1 / ×4 / ×8 / ×16)

capsules는 1017에서 돌린 기존 결과(outputs/sim_*)를 그대로 읽고, 나머지는 outputs/by_category/{카테고리}/sim_{카테고리}_w{배율}.
실행: python summarize_categories.py  → outputs/category_summary.md
"""
from __future__ import annotations

import glob
import os

import pandas as pd

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2",
              "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]
WEIGHTS = (1, 4, 8, 16)
CAPSULES_TAGS = {1: "additive_k10", 4: "w4", 8: "w8", 16: "w16"}  # 1017 실험 당시 이름 (×1 = 당시 기본값)


def sim_dir(cat, w):
    if cat == "capsules":
        return os.path.join(BASE, f"sim_{CAPSULES_TAGS[w]}")
    return os.path.join(BASE, "by_category", cat, f"sim_{cat}_w{w}")


def read(d, kind):
    files = sorted(glob.glob(os.path.join(d, f"seed*_{kind}.csv")))
    return pd.concat([pd.read_csv(f) for f in files]) if files else None


def threshold_row(cat, w=8):
    d = sim_dir(cat, w)
    h, st = read(d, "heldout"), read(d, "steps")
    if h is None or st is None:
        return None
    last = h[h.step == h.step.max()]
    fixed, adapt, fixed_thr, adapt_thr = [], [], [], []
    for seed, x in last.groupby("seed"):
        s = st[st.seed == seed]
        thr_fixed = s[s.active].iloc[0].threshold  # 정상 10장이 되어 처음 계산된 값
        good = x[x.label == 0]
        fixed.append((good.score > thr_fixed).mean())
        adapt.append((good.score > good.threshold.iloc[0]).mean())
        fixed_thr.append(thr_fixed)
        adapt_thr.append(x.threshold.iloc[0])
    n = len(fixed)
    return {"카테고리": cat, "seed": n,
            "고정 과검출률": f"{100 * sum(fixed) / n:.1f}%",
            "고정 threshold": f"{min(fixed_thr):.2f} ~ {max(fixed_thr):.2f}",
            "Adaptive 과검출률": f"{100 * sum(adapt) / n:.1f}%",
            "Adaptive threshold": f"{pd.Series(adapt_thr).mean():.2f} ± {pd.Series(adapt_thr).std():.2f}",
            "_fixed": sum(fixed) / n, "_adapt": sum(adapt) / n}


def auroc_row(cat):
    row = {"카테고리": cat}
    for w in WEIGHTS:
        ev = read(sim_dir(cat, w), "eval")
        if ev is None:
            row[f"×{w}"] = None
            continue
        last = ev[ev.step == ev.step.max()]
        row[f"×{w}"] = last.image_auroc.mean()
        row[f"_n{w}"] = last.seed.nunique()
    return row


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    out = []
    rows = [r for r in (threshold_row(c) for c in CATEGORIES) if r]
    t1 = pd.DataFrame(rows)
    if len(t1):
        mean = {"카테고리": "**평균**", "seed": "", "고정 과검출률": f"**{100 * t1._fixed.mean():.1f}%**",
                "고정 threshold": "", "Adaptive 과검출률": f"**{100 * t1._adapt.mean():.1f}%**", "Adaptive threshold": ""}
        t1 = pd.concat([t1.drop(columns=["_fixed", "_adapt"]), pd.DataFrame([mean])])
        out += ["## 표 1. Threshold 방식 비교 (가산점 ×8, 풀 끝 시점 held-out 정상)", "",
                "- 고정: 정상 10장 시점 threshold 값을 끝까지 사용. threshold 칸은 seed 5개의 최소 ~ 최대",
                "- Adaptive: 매 적재마다 갱신. threshold 칸은 seed 5개의 평균 ± 표준편차", "", md(t1), ""]

    t2 = pd.DataFrame([auroc_row(c) for c in CATEGORIES])
    wcols = [f"×{w}" for w in WEIGHTS]
    mean = {"카테고리": "**평균**", **{c: t2[c].mean() for c in wcols}}
    best = t2[wcols].idxmax(axis=1)
    show = t2[["카테고리"] + wcols].copy()
    for i, b in best.items():
        for c in wcols:
            v = show.at[i, c]
            show.at[i, c] = "-" if pd.isna(v) else (f"**{v:.3f}**" if c == b else f"{v:.3f}")
    show = pd.concat([show, pd.DataFrame([{k: (f"**{v:.3f}**" if k != "카테고리" else v) for k, v in mean.items()}])])
    out += ["## 표 2. 결함 가산점 배율별 image AUROC (풀 끝 시점 held-out, seed 5개 평균)", "",
            "카테고리별 가장 높은 값은 굵게 표시", "", md(show), ""]

    text = "\n".join(out)
    print(text)
    with open(os.path.join(BASE, "category_summary.md"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
