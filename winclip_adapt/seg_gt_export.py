"""실험 결과에서 카테고리별 segmentation 모델을 골라 앱용 파일로 묶기.

고르는 규칙: hires 계열(hires / hires_ft_l3 / hires_ft_all) 중 val 목표 점수가 가장 높은 것.
  (held-out 평가 점수는 고를 때 쓰지 않음. 동점이면 더 단순한 쪽: 고정 → l3 → all)
저장: seg_models/visa/{cat}.pt = {head, decoder, t, min_area, variant, eval(held-out 결과, 참고용)}
      seg_models/visa/index.json = 카테고리별 선택 결과
실행: python seg_gt_export.py
"""
from __future__ import annotations

import json
import os

import torch

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs", "seg_gt")
DEST = os.path.join(BASE, "seg_models", "visa")
ORDER = ["hires", "hires_ft_l3", "hires_ft_all"]
CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2",
              "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]


def main():
    os.makedirs(DEST, exist_ok=True)
    index = {}
    for cat in CATEGORIES:
        rows = json.load(open(os.path.join(OUT, "head_eval", f"{cat}.json")))
        cands = [v for v in ORDER if os.path.exists(os.path.join(OUT, "heads", f"{cat}_{v}.pt"))]
        val = {v: next(r["val_obj"] for r in rows if r["variant"] == v) for v in cands}
        pick = max(cands, key=lambda v: (val[v], -ORDER.index(v)))
        dec = torch.load(os.path.join(OUT, "heads", f"{cat}_{pick}.pt"), weights_only=False)
        head = torch.load(os.path.join(OUT, "heads", dec["head"]), weights_only=False)
        ev = {r["memory"]: {k: r[k] for k in ("dice", "iou", "n_comp", "normal_clean")}
              for r in rows if r["variant"] == pick}
        torch.save({"category": cat, "variant": pick, "t": dec["t"], "min_area": dec["min_area"],
                    "head": {k: head[k] for k in ("state_dict", "feat_dim", "use_feat", "use_map", "map_keys",
                                                  "f_mean", "f_std")},
                    "decoder": {k: dec.get(k) for k in ("state_dict", "backbone_state_dict", "img_size", "out_res",
                                                        "finetune")},
                    "eval": ev, "val_obj": val}, os.path.join(DEST, f"{cat}.pt"))
        index[cat] = {"variant": pick, "t": dec["t"], "min_area": dec["min_area"], "val_obj": val, "eval": ev}
        print(f"{cat:11s} → {pick:13s} val {val}  held-out Dice general {ev['general']['dice']:.3f} "
              f"seed {ev['seed']['dice']:.3f}", flush=True)
    with open(os.path.join(DEST, "index.json"), "w") as f:
        json.dump(index, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
