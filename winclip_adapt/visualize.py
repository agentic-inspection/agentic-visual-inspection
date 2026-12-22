"""6단계: 시뮬레이션 결과 그림 (계획서 10절 산출물 1~3).

실행: python visualize.py --tag <최종안 태그> [--compare <처음 설계 태그>] [--seed 0]
출력: outputs/figures/
- 1_curves.png         누적량별 held-out image/pixel AUROC, F1, 오탐률 (seed 평균 ± 표준편차)
- 2_histograms.png     단계별 held-out 정상/결함 점수 분포 + threshold
- 3_heatmaps_success.png / 3_heatmaps_failure.png  같은 이미지의 zero-shot vs 누적 후 heatmap
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from sklearn.metrics import roc_auc_score

import wc_config as config
import wc_data as data
from winclip_model import upsample

# ---- 색 / 글꼴 (dataviz 기본 팔레트 첫 3색: 모든 조합 검증된 슬롯) ----
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"   # 파랑 / 주황 / 청록
HEAT = LinearSegmentedColormap.from_list("heat", ["#fde9e4", "#e34948", "#7a1414"])  # 단일 색상 계열 (빨강)

FONT = "/opt/agentic-visual-inspection/external/DN/NanumGothic.ttf"
if os.path.exists(FONT):
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
})

FIG_DIR = os.path.join(config.OUTPUT_DIR, "figures")


def sim_dir(tag):
    return os.path.join(config.OUTPUT_DIR, f"sim_{tag}")


def read_all(tag, kind):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(sim_dir(tag), f"seed*_{kind}.csv")))])


# ---------------- 1. 누적량 곡선 ----------------
def plot_curves(tag, compare, labels, compare2=None):
    series = [(tag, labels[0], S1)] + ([(compare, labels[1], S2)] if compare else [])
    if compare2:
        series.append((compare2, labels[2], S3))
    bl = read_all(tag, "baselines")
    refs = {"zero-shot": bl[bl.method == "zero_shot"], "WinCLIP+ 1-shot": bl[bl.method == "winclip+_1shot"]}
    panels = [("image_auroc", "image AUROC"), ("pixel_auroc", "pixel AUROC"),
              ("f1", "F1 (현재 threshold)"), ("fpr", "정상 오탐률 (현재 threshold)")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    for ax, (m, title) in zip(axes.flat, panels):
        ends = []
        for t, lab, col in series:
            g = read_all(t, "eval").groupby("step")[m]
            mu, sd = g.mean(), g.std().fillna(0)
            ax.fill_between(mu.index, mu - sd, mu + sd, color=col, alpha=0.14, linewidth=0)
            ax.plot(mu.index, mu.values, color=col, linewidth=2, label=lab)
            ends.append([mu.values[-1], mu.values[-1], mu.index[-1]])
        # 끝 값 라벨이 겹치지 않게 세로 간격 확보 (y축 범위의 5%)
        lo, hi = ax.get_ylim()
        gap = 0.05 * (hi - lo)
        ends.sort(key=lambda e: e[1])
        for k in range(1, len(ends)):
            ends[k][1] = max(ends[k][1], ends[k - 1][1] + gap)
        for v, ypos, x in ends:
            ax.annotate(f"{v:.3f}", (x, ypos), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=9, color=INK2, annotation_clip=False)
        if m in ("image_auroc", "pixel_auroc"):
            for name, x in refs.items():
                v = x[m].mean()
                ax.axhline(v, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
                ax.annotate(f"{name} {v:.3f}", (0, v), xytext=(4, 3), textcoords="offset points",
                            fontsize=8.5, color=INK2)
        ax.set_title(title, loc="left")
        ax.set_xlabel("풀에서 검수·적재한 이미지 수")
        ax.set_xlim(0, 640)
    axes[0, 0].legend(loc="lower right", frameon=False)
    n_seed = read_all(tag, "eval").seed.nunique()
    fig.suptitle(f"누적량에 따른 held-out 성능 (seed {n_seed}개 평균, 띠 = ±1 표준편차)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    out = os.path.join(FIG_DIR, "1_curves.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ---------------- 2. 점수 분포 히스토그램 ----------------
def plot_histograms(tag, seed):
    h = read_all(tag, "heldout")
    h = h[h.seed == seed]
    last = int(h.step.max())
    steps = [s for s in (0, 50, 200, last) if s in set(h.step)]
    fig, axes = plt.subplots(1, len(steps), figsize=(4 * len(steps), 3.6), constrained_layout=True)
    for ax, s in zip(axes, steps):
        x = h[h.step == s]
        thr = float(x.threshold.iloc[0])
        lo, hi = x.score.min(), x.score.max()
        bins = np.linspace(lo, hi, 26)
        ax.hist(x[x.label == 0].score, bins=bins, color=S1, alpha=0.75, label="정상", edgecolor=SURFACE, linewidth=1)
        ax.hist(x[x.label == 1].score, bins=bins, color=S2, alpha=0.75, label="결함", edgecolor=SURFACE, linewidth=1)
        ax.axvline(thr, color=INK, linewidth=1.5)
        ax.annotate(f"threshold {thr:.2f}", (thr, ax.get_ylim()[1]), xytext=(3, -12), textcoords="offset points",
                    fontsize=8.5, color=INK)
        auc = roc_auc_score(x.label, x.score)
        unit = "zero-shot 결함 확률" if s == 0 else "정규화 점수"
        ax.set_title(f"{s}장 누적 · AUROC {auc:.3f}", loc="left")
        ax.set_xlabel(unit)
    axes[0].set_ylabel("held-out 이미지 수")
    axes[0].legend(frameon=False)
    fig.suptitle(f"단계별 held-out 점수 분포와 threshold (seed {seed}, 정상 60 / 결함 50)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    out = os.path.join(FIG_DIR, "2_histograms.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ---------------- 3. heatmap 비교 ----------------
def _per_image_pixel_auc(pm, gt):
    return float(roc_auc_score(gt.ravel(), pm.ravel())) if gt.any() else float("nan")


def plot_heatmaps(tag, seed):
    snap = torch.load(os.path.join(sim_dir(tag), f"seed{seed}_snapshots.pt"), weights_only=False)["snapshots"]
    last = max(snap)
    s0, sN = snap[0], snap[last]
    ids = s0["held_ids"]
    samples = {s.image_id: s for s in data.list_split("test")}
    m0 = upsample(s0["held_maps"], config.EVAL_MASK_SIZE).numpy()
    mN = upsample(sN["held_maps"], config.EVAL_MASK_SIZE).numpy()
    thrN = sN["threshold"]
    rows = []
    for j, iid in enumerate(ids):
        smp = samples[iid]
        gt = data.load_mask(smp)
        rows.append({"j": j, "id": iid, "label": smp.label, "score": float(sN["held_scores"][j]),
                     "pred": float(sN["held_scores"][j]) > thrN,
                     "auc0": _per_image_pixel_auc(m0[j], gt), "aucN": _per_image_pixel_auc(mN[j], gt)})
    df = pd.DataFrame(rows)
    bad = df[df.label == 1].copy()
    bad["gain"] = bad.aucN - bad.auc0
    success = bad[bad.pred].sort_values("gain", ascending=False).head(4)
    fail = pd.concat([bad[~bad.pred].sort_values("score").head(3),
                      df[(df.label == 0) & df.pred].sort_values("score", ascending=False).head(2)])

    def draw(sel, name, title):
        if sel.empty:
            return None
        fig, axes = plt.subplots(len(sel), 3, figsize=(11, 2.6 * len(sel)), constrained_layout=True, squeeze=False)
        for r, (_, row) in enumerate(sel.iterrows()):
            smp = samples[row.id]
            img = np.asarray(data.load_image(smp.image_path).resize(config.EVAL_MASK_SIZE[::-1]))
            gt = data.load_mask(smp)
            for c, (pm, cap) in enumerate([(None, "원본 + GT"), (m0[row.j], "zero-shot"),
                                           (mN[row.j], f"{last}장 누적 후")]):
                ax = axes[r, c]
                ax.imshow(img)
                if pm is not None:
                    v = (pm - pm.min()) / (pm.max() - pm.min() + 1e-8)  # 이미지별 0~1 표시용 정규화
                    rgba = HEAT(v)
                    rgba[..., 3] = np.clip((v - 0.5) / 0.5, 0, 1) * 0.85  # 상위 절반만, 높을수록 진하게
                    ax.imshow(rgba)
                if gt.any():
                    ax.contour(gt, levels=[0.5], colors=[S3], linewidths=1.2)
                ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
                if c == 0:
                    kind = "결함" if row.label else "정상"
                    verdict = "결함 판정" if row.pred else "정상 판정"
                    ax.set_title(f"{row.id} · 실제 {kind} → {verdict}", loc="left", fontsize=9)
                elif c == 1 and row.label:
                    ax.set_title(f"{cap} · pixel AUROC {row.auc0:.3f}", loc="left", fontsize=9)
                elif c == 2:
                    extra = f" · pixel AUROC {row.aucN:.3f}" if row.label else ""
                    ax.set_title(f"{cap} · 점수 {row.score:.2f} (thr {thrN:.2f}){extra}", loc="left", fontsize=9)
                else:
                    ax.set_title(cap, loc="left", fontsize=9)
        fig.suptitle(title + " (청록 선 = GT 결함, 빨강 = heatmap 상위 절반, 진할수록 이상)", x=0.01, ha="left",
                     fontsize=11, fontweight="bold")
        out = os.path.join(FIG_DIR, name)
        fig.savefig(out, dpi=130)
        plt.close(fig)
        return out

    return [draw(success, "3_heatmaps_success.png", f"성공 사례: 누적 후 결함 판정 + 위치 개선 큰 순 (seed {seed})"),
            draw(fail, "3_heatmaps_failure.png", f"실패 사례: 누적 후에도 놓친 결함 / 오탐 정상 (seed {seed})")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--compare", default=None)
    ap.add_argument("--compare2", default=None, help="세 번째 비교선 (예: 정상 DB만)")
    ap.add_argument("--labels", nargs="+", default=["최종안", "처음 설계", "정상 DB만"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)
    outs = [plot_curves(args.tag, args.compare, args.labels, args.compare2), plot_histograms(args.tag, args.seed)]
    outs += plot_heatmaps(args.tag, args.seed)
    for o in outs:
        if o:
            print("[saved]", o)


if __name__ == "__main__":
    main()
