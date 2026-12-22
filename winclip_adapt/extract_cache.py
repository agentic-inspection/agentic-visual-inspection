"""2단계: 이미지별 WinCLIP feature와 S_text를 미리 뽑아 split 단위 .pt로 저장.

CLIP 가중치가 고정이므로 한 번 뽑으면 이후 시뮬레이션은 이 캐시만 사용합니다.

cache/{split}.pt 구성 (이미지 순서 = data.list_split 순서):
- image_ids, labels, image_paths
- image_emb      (N, D)       fp16
- window_emb     {k: (N, Nk, D)} fp16
- patch_emb      (N, P, W)    fp16
- global_text    (N,)         이미지 전체 S_text
- window_text    {k: (N, Nk)} window별 S_text
- text_map       {k: (N, g, g)} 스케일별 S_text patch map (조화평균 집계)
- meta           백본·해상도·스케일·프롬프트 대상 (캐시 무효화 확인용)
- text_emb       (2, D)

실행: python extract_cache.py [train test]
"""
from __future__ import annotations

import os
import sys
import time

import torch

import wc_config as config
import wc_data as data
from winclip_model import WinCLIP, harmonic_aggregate


def cache_meta(model: WinCLIP) -> dict:
    return {
        "backbone": config.BACKBONE, "pretrained": config.PRETRAINED, "image_size": config.IMAGE_SIZE,
        "scales": list(model.scales), "grid": model.grid, "temperature": config.TEMPERATURE,
        "object_name": config.OBJECT_NAME, "category": config.CATEGORY,
    }


def cache_path(split: str) -> str:
    return os.path.join(config.CACHE_DIR, f"{config.CATEGORY}_{split}.pt")


@torch.no_grad()
def extract_split(model: WinCLIP, split: str) -> dict:
    samples = data.list_split(split)
    acc = {"image_emb": [], "patch_emb": [], "global_text": [],
           "window_emb": {k: [] for k in model.scales},
           "window_text": {k: [] for k in model.scales},
           "text_map": {k: [] for k in model.scales}}
    for i in range(0, len(samples), config.BATCH_SIZE):
        chunk = samples[i:i + config.BATCH_SIZE]
        feats = model.encode_images(model.preprocess([data.load_image(s.image_path) for s in chunk]))
        acc["image_emb"].append(feats.image_emb.half().cpu())
        acc["patch_emb"].append(feats.patch_emb.half().cpu())
        acc["global_text"].append(model.text_scores(feats.image_emb).float().cpu())
        for k in model.scales:
            wt = model.text_scores(feats.window_emb[k])
            acc["window_emb"][k].append(feats.window_emb[k].half().cpu())
            acc["window_text"][k].append(wt.float().cpu())
            acc["text_map"][k].append(harmonic_aggregate(wt, model.masks[k], model.grid).float().cpu())
    out = {
        "image_ids": [s.image_id for s in samples],
        "image_paths": [s.image_path for s in samples],
        "labels": torch.tensor([s.label for s in samples]),
        "meta": cache_meta(model),
        "text_emb": model.text_emb.float().cpu(),
        "image_emb": torch.cat(acc["image_emb"]),
        "patch_emb": torch.cat(acc["patch_emb"]),
        "global_text": torch.cat(acc["global_text"]),
    }
    for key in ("window_emb", "window_text", "text_map"):
        out[key] = {k: torch.cat(v) for k, v in acc[key].items()}
    return out


def load_cache(split: str) -> dict:
    path = cache_path(split)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} 없음. 먼저 python extract_cache.py {split}")
    c = torch.load(path, map_location="cpu", weights_only=False)
    expected = {"backbone": config.BACKBONE, "pretrained": config.PRETRAINED, "image_size": config.IMAGE_SIZE,
                "scales": list(config.WINDOW_SCALES), "object_name": config.OBJECT_NAME,
                "category": config.CATEGORY, "temperature": config.TEMPERATURE}
    stale = {k: (c["meta"].get(k), v) for k, v in expected.items() if c["meta"].get(k) != v}
    if stale:
        raise RuntimeError(f"캐시 설정이 현재 config와 다름 (캐시, 현재): {stale}. 다시 추출하세요.")
    return c


def main(splits):
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    model = WinCLIP()
    for split in splits:
        t0 = time.time()
        c = extract_split(model, split)
        torch.save(c, cache_path(split))
        size_mb = os.path.getsize(cache_path(split)) / 1e6
        print(f"[{split}] {len(c['image_ids'])}장, 정상 {int((c['labels'] == 0).sum())} / 결함 "
              f"{int(c['labels'].sum())}, {time.time() - t0:.1f}s, {size_mb:.0f}MB → {cache_path(split)}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["train", "test"])
