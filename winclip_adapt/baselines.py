"""비교군: WinCLIP zero-shot (메모리 없음), WinCLIP+ K-shot (정상 K장 고정).

K-shot은 threshold를 정할 정상 점수가 없으므로 threshold와 무관한 AUROC만 보고합니다.
WinCLIP+ 방식: map = (zero-shot map + few-shot map) / 2, few-shot map = 수준별 (1 - c_N)/2 map의 평균,
image score = (이미지 전체 점수 + map 최댓값) / 2.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import wc_config as config
from memory_bank import MemoryBank
from scorer import AdaptiveScorer, Batch, image_score_from_map, zero_shot_map
from winclip_model import upsample


@torch.no_grad()
def winclip_plus(normal_batch: Batch, eval_batch: Batch) -> Dict[str, torch.Tensor]:
    bank = MemoryBank()
    for j in range(len(normal_batch)):
        bank.add_normal(normal_batch.image_ids[j], {lv: v[j] for lv, v in normal_batch.feats.items()})
    sc = AdaptiveScorer(bank)
    dev = bank.device
    vis, _ = sc.visual(eval_batch.feats)  # 결함 DB가 비어 있으므로 (1 - c_N)/2
    zs = zero_shot_map({k: v.to(dev) for k, v in eval_batch.text_map.items()}, eval_batch.global_text.to(dev))
    final = (zs + vis) / 2
    return {"final_map": final, "image_score": image_score_from_map(eval_batch.global_text.to(dev), final)}


def auroc(out: Dict[str, torch.Tensor], labels: np.ndarray, gt_masks: np.ndarray) -> Dict[str, float]:
    pm = upsample(out["final_map"].float(), config.EVAL_MASK_SIZE).cpu().numpy()
    return {"image_auroc": float(roc_auc_score(labels, out["image_score"].cpu().numpy())),
            "pixel_auroc": float(roc_auc_score(gt_masks.ravel(), pm.ravel()))}


def kshot_rows(pool_normal_batch_fn, eval_batch: Batch, labels, gt_masks, ks: List[int] = (1, 2, 4)):
    """pool_normal_batch_fn(k) → 풀 순서상 처음 k장의 정상 Batch."""
    rows = []
    for k in ks:
        m = auroc(winclip_plus(pool_normal_batch_fn(k), eval_batch), labels, gt_masks)
        rows.append({"method": f"winclip+_{k}shot", "k": k, **m})
    return rows
