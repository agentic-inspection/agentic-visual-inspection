"""5단계 결과 요약: seed 평균 ± 표준편차.

실행: python summarize_sim.py [refresh frozen]
"""
from __future__ import annotations

import glob
import os
import sys

import pandas as pd

import wc_config as config

METRICS = ["image_auroc", "pixel_auroc", "f1", "fpr", "tpr"]
STEPS = (0, 50, 100, 200, 300, 400, 500, 592)


def fmt(g):
    return g.mean().map("{:.3f}".format) + " ± " + g.std().fillna(0).map("{:.3f}".format)


def summarize(tag):
    d = os.path.join(config.OUTPUT_DIR, f"sim_{tag}")
    ev = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "seed*_eval.csv")))])
    st = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "seed*_steps.csv")))])
    bl = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "seed*_baselines.csv")))])
    seeds = sorted(ev["seed"].unique())
    print(f"\n===== {tag} (seed {seeds}) =====")

    print("\n[누적량별 held-out 지표]")
    sub = ev[ev["step"].isin(STEPS)]
    g = sub.groupby("step")
    tab = pd.DataFrame({m: fmt(g[m]) for m in METRICS + ["threshold"]})
    tab.insert(0, "결함DB", g["n_defect"].mean().round(1))
    tab.insert(0, "정상DB", g["n_normal"].mean().round(1))
    tab.insert(0, "λ", g["lam"].mean().round(3))
    print(tab.to_string())

    print("\n[비교군]")
    g = bl.groupby("method", sort=False)
    print(pd.DataFrame({m: fmt(g[m]) for m in ["image_auroc", "pixel_auroc", "f1", "fpr"] if m in bl}).to_string())

    print("\n[풀 진행 중 판정 (검수 전)]")
    st["phase"] = pd.cut(st["step"], [0, 100, 300, 592], labels=["1-100", "101-300", "301-592"])
    rows = []
    for ph, x in st.groupby("phase", observed=True):
        good, bad = x[x.label == 0], x[x.label == 1]
        rows.append({"구간": ph, "정상 오탐률": f"{(good.pred == 1).mean():.3f}",
                     "결함 검출률": f"{(bad.pred == 1).mean():.3f}", "틀림(검수 2) 비율": f"{(x.review == 2).mean():.3f}"})
    print(pd.DataFrame(rows).to_string(index=False))

    bad = st[st.label == 1]
    print("\n[저장된 결함 조각이 GT 결함 patch에 닿는 비율 (보고용)]")
    rows = []
    for lv in config.LEVELS:
        stored = bad[f"stored_{lv}"].sum()
        hits = bad[f"hit_{lv}"].sum()
        rows.append({"수준": lv, "저장 조각 수": int(stored), "GT 적중": int(hits),
                     "적중률": f"{hits / max(stored, 1):.3f}",
                     "무작위로 골랐을 때": f"{bad[f'base_{lv}'].mean():.3f}"})
    print(pd.DataFrame(rows).to_string(index=False))
    return ev


def compare(tags, steps=(50, 200, 592)):
    """버전별 핵심 지표 한 표: 누적 시점별 image / pixel AUROC, 끝 시점 F1·오탐률, 결함 조각 GT 적중률."""
    rows = []
    for t in tags:
        d = os.path.join(config.OUTPUT_DIR, f"sim_{t}")
        ev = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "seed*_eval.csv")))])
        st = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "seed*_steps.csv")))])
        row = {"버전": t}
        for s in steps:
            x = ev[ev.step == s]
            row[f"img@{s}"] = f"{x.image_auroc.mean():.3f}"
            row[f"pix@{s}"] = f"{x.pixel_auroc.mean():.3f}"
        last = ev[ev.step == ev.step.max()]
        row["F1"] = f"{last.f1.mean():.3f}"
        row["오탐률"] = f"{last.fpr.mean():.3f}"
        row["검출률"] = f"{last.tpr.mean():.3f}"
        bad = st[st.label == 1]
        if "stored_patch" in bad and bad["stored_patch"].sum() > 0:
            row["patch 적중률"] = f"{bad.hit_patch.sum() / bad.stored_patch.sum():.3f}"
        rows.append(row)
    bl = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(
        config.OUTPUT_DIR, f"sim_{tags[0]}", "seed*_baselines.csv")))])
    for m, x in bl[bl.method != "proposed_final"].groupby("method", sort=False):
        rows.append({"버전": m, f"img@{steps[-1]}": f"{x.image_auroc.mean():.3f}",
                     f"pix@{steps[-1]}": f"{x.pixel_auroc.mean():.3f}"})
    print(pd.DataFrame(rows).fillna("").to_string(index=False))


def main(tags):
    if tags and tags[0] == "--compare":
        compare(tags[1:])
        return
    evs = {t: summarize(t) for t in tags}
    if len(evs) == 2:
        print("\n[A(refresh) vs B(frozen): 풀 끝 시점]")
        rows = []
        for t, ev in evs.items():
            last = ev[ev.step == ev.step.max()]
            rows.append({"방식": t, **{m: f"{last[m].mean():.3f} ± {last[m].std():.3f}" for m in METRICS},
                         "threshold": f"{last.threshold.mean():.2f} ± {last.threshold.std():.2f}"})
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or ["refresh", "frozen"])
