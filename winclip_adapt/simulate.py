"""5단계: 풀을 한 장씩 흘리며 판정 → GT 검수 → 적재 → threshold 갱신, 주기적으로 held-out 평가.

실행 (도커 sdm_ollama):
    WINCLIP_DEVICE=cuda:0 python simulate.py --seeds 0 1
    WINCLIP_NORM_MODE=frozen WINCLIP_DEVICE=cuda:1 python simulate.py --seeds 0 --tag frozen

출력 (outputs/sim_{tag}/):
- seed{s}_steps.csv     풀 이미지별 판정·검수·threshold·적재 결과 (+ 결함 조각 GT 적중, 보고용)
- seed{s}_eval.csv      평가 시점별 held-out 지표
- seed{s}_heldout.csv   평가 시점별 held-out 이미지 점수 (히스토그램용)
- seed{s}_baselines.csv zero-shot / WinCLIP+ K-shot
- seed{s}_snapshots.pt  체크포인트 시점의 held-out map, 정상 자기 빼고 점수, threshold (그림용)
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score

import wc_config as config
import wc_data as data
import splits
from baselines import auroc, kshot_rows
from extract_cache import load_cache
from memory_bank import MemoryBank
from scorer import AdaptiveScorer, GRID, batch_from_cache
from winclip_model import upsample

EVAL_EVERY = 25
CHECKPOINTS = (0, 50, 200)  # + 풀 끝 (히스토그램 / heatmap 비교용)


def merge_caches(*caches):
    out = {"image_ids": [], "labels": torch.cat([c["labels"] for c in caches]),
           "image_emb": torch.cat([c["image_emb"] for c in caches]),
           "patch_emb": torch.cat([c["patch_emb"] for c in caches]),
           "global_text": torch.cat([c["global_text"] for c in caches])}
    for c in caches:
        out["image_ids"] += c["image_ids"]
    for key in ("window_emb", "window_text", "text_map"):
        out[key] = {k: torch.cat([c[key][k] for c in caches]) for k in caches[0][key]}
    return out


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))  # 결함 줄에만 있는 칸 포함
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


class HeldOut:
    def __init__(self, cache, index, ids, samples):
        self.idx = [index[i] for i in ids]
        self.ids = ids
        self.labels = cache["labels"][self.idx].numpy()
        self.gt = np.stack([data.load_mask(samples[i]) for i in ids])
        self.batch = batch_from_cache(cache, self.idx)

    def evaluate(self, sc: AdaptiveScorer):
        out = sc.score(self.batch)
        s = out["image_score"].cpu().numpy()
        pred = s > sc.state.threshold
        y = self.labels.astype(bool)
        pm = upsample(out["final_map"].float(), config.EVAL_MASK_SIZE).cpu().numpy()
        m = {"image_auroc": roc_auc_score(y, s), "pixel_auroc": roc_auc_score(self.gt.ravel(), pm.ravel()),
             "f1": f1_score(y, pred, zero_division=0),
             "fpr": float((pred & ~y).sum() / max((~y).sum(), 1)),
             "tpr": float((pred & y).sum() / max(y.sum(), 1))}
        return m, s, out["final_map"].float().cpu()


def stored_window_hits(sc: AdaptiveScorer, scored: dict, patch_gt: np.ndarray):
    """적재될 결함 window가 GT 결함 patch에 닿는 비율 (보고용). add_defect와 같은 선택 규칙."""
    cand = sc.defect_candidates(scored)
    gt = torch.from_numpy(patch_gt.reshape(-1)).to(sc.bank.device)
    hits, n_all, base = {}, 0, {}
    for lv, s in cand.items():
        valid = torch.isfinite(s)
        order = torch.argsort(torch.where(valid, s, torch.full_like(s, -float("inf"))), descending=True)
        order = order[:min(config.DEFECT_TOP_K, int(valid.sum()))]
        touch = gt if lv not in sc.masks else gt[sc.masks[lv]].any(dim=1)
        hits[lv] = int(touch[order].sum())
        n_all += len(order)
        base[lv] = float(touch.float().mean())  # 아무 window나 골랐을 때 닿을 확률
    return hits, n_all, base


def run_seed(seed, cache, index, samples, out_dir):
    split = splits.load_or_make(seed)
    held = HeldOut(cache, index, split["held_out"], samples)
    sc = AdaptiveScorer(MemoryBank(forbidden_ids=split["held_out"]))
    sc.refresh()
    pool = split["pool"]
    last = len(pool)
    eval_steps = sorted(set(range(0, last + 1, EVAL_EVERY)) | set(CHECKPOINTS) | {last})

    step_rows, eval_rows, held_rows, snaps = [], [], [], {}

    def do_eval(step):
        m, s, maps = held.evaluate(sc)
        st = sc.state
        eval_rows.append({"seed": seed, "step": step, "n_normal": sc.bank.count("normal"),
                          "n_defect": sc.bank.count("defect"), "lam": round(st.lam, 4),
                          "active": st.active, "threshold": round(st.threshold, 4),
                          **{k: round(float(v), 4) for k, v in m.items()}})
        for iid, lab, sc_ in zip(held.ids, held.labels, s):
            held_rows.append({"seed": seed, "step": step, "image_id": iid, "label": int(lab),
                              "score": round(float(sc_), 4), "threshold": round(st.threshold, 4)})
        if step in CHECKPOINTS or step == last:
            snaps[step] = {"held_ids": held.ids, "held_maps": maps, "held_scores": s,
                           "threshold": st.threshold, "normal_scores": dict(st.normal_scores), "lam": st.lam,
                           "active": st.active}

    t0 = time.time()
    do_eval(0)
    for t, iid in enumerate(pool, start=1):
        one = batch_from_cache(cache, [index[iid]])
        scored = sc.score(one)
        score = float(scored["image_score"][0])
        thr = sc.state.threshold
        pred = int(score > thr)
        label = int(cache["labels"][index[iid]])
        review = 1 if pred == label else 2  # 1 맞음 → 판정대로, 2 틀림 → 반대 DB (= 정답 DB)
        row = {"seed": seed, "step": t, "image_id": iid, "label": label, "score": round(score, 4),
               "threshold": round(thr, 4), "pred": pred, "review": review, "lam": round(sc.state.lam, 4),
               "active": sc.state.active}
        if label == 1:
            hits, n_stored, base = stored_window_hits(sc, scored, data.patch_mask_grid(samples[iid], GRID))
            row.update({f"hit_{lv}": hits[lv] for lv in hits})
            row.update({f"base_{lv}": round(base[lv], 4) for lv in base})
        stored = sc.add_reviewed(one, is_defect=bool(label),
                                 record={"pred": pred, "review": review, "score": score, "threshold": thr,
                                         "image_path": samples[iid].image_path},
                                 scored=scored)
        if label == 1:
            row.update({f"stored_{lv}": n for lv, n in stored.items()})
        step_rows.append(row)
        if t in eval_steps:
            do_eval(t)
        if t % 100 == 0:
            e = eval_rows[-1]
            print(f"[seed {seed}] {t}/{last} {time.time() - t0:.0f}s 정상 {sc.bank.count('normal')} "
                  f"결함 {sc.bank.count('defect')} thr {sc.state.threshold:.3f} "
                  f"(최근 평가 step {e['step']}: image {e['image_auroc']}, pixel {e['pixel_auroc']})", flush=True)

    # 비교군
    pool_normals = [index[i] for i in pool if int(cache["labels"][index[i]]) == 0]
    base_rows = [{"method": "zero_shot", "k": 0,
                  **{k: eval_rows[0][k] for k in ("image_auroc", "pixel_auroc", "f1", "fpr", "tpr")}}]
    base_rows += kshot_rows(lambda k: batch_from_cache(cache, pool_normals[:k]), held.batch, held.labels, held.gt)
    base_rows.append({"method": "proposed_final", "k": last,
                      **{k: eval_rows[-1][k] for k in ("image_auroc", "pixel_auroc", "f1", "fpr", "tpr")}})
    for r in base_rows:
        r["seed"] = seed

    write_csv(os.path.join(out_dir, f"seed{seed}_steps.csv"), step_rows)
    write_csv(os.path.join(out_dir, f"seed{seed}_eval.csv"), eval_rows)
    write_csv(os.path.join(out_dir, f"seed{seed}_heldout.csv"), held_rows)
    write_csv(os.path.join(out_dir, f"seed{seed}_baselines.csv"), base_rows)
    torch.save({"snapshots": snaps, "history": sc.history, "split": split},
               os.path.join(out_dir, f"seed{seed}_snapshots.pt"))
    print(f"[seed {seed}] 완료 {time.time() - t0:.0f}s → {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--tag", default=None, help="출력 폴더 이름 (기본: 정규화 방식)")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("WINCLIP_THREADS", "4")))  # 여러 프로세스 동시 실행 시 CPU 과부하 방지
    tag = args.tag or config.NORMALIZATION_MODE
    out_dir = os.path.join(config.OUTPUT_DIR, f"sim_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[config] norm={config.NORMALIZATION_MODE} visual={config.VISUAL_MODE} defect_db={config.USE_DEFECT_DB} device={config.DEVICE} k={config.LAMBDA_K} "
          f"p={config.THRESHOLD_PERCENTILE} N_MIN={config.N_MIN} K={config.DEFECT_TOP_K} w={config.DEFECT_BONUS_WEIGHT} filter={config.DEFECT_FILTER_PERCENTILE}", flush=True)

    cache = merge_caches(load_cache("train"), load_cache("test"))
    index = {iid: i for i, iid in enumerate(cache["image_ids"])}
    samples = {s.image_id: s for s in data.list_split("train") + data.list_split("test")}
    for seed in args.seeds:
        run_seed(seed, cache, index, samples, out_dir)


if __name__ == "__main__":
    main()
