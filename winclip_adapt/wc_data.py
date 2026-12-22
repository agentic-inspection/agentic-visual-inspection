"""VisA 1cls 폴더 목록과 이미지·마스크 로딩."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from PIL import Image

import wc_config as config

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


@dataclass(frozen=True)
class Sample:
    image_id: str            # 예: "train/good/000"
    image_path: str
    label: int               # 0 정상, 1 결함
    mask_path: Optional[str]


def _list_images(directory: str) -> List[str]:
    if not os.path.isdir(directory):
        return []
    return sorted(f for f in os.listdir(directory) if f.lower().endswith(IMG_EXTS))


def list_split(split: str, category: str = config.CATEGORY, root: str = config.DATA_ROOT) -> List[Sample]:
    """split: "train" 또는 "test". 결과는 파일명 순서로 고정됩니다."""
    base = os.path.join(root, category)
    samples: List[Sample] = []
    for state, label in (("good", 0), ("bad", 1)):
        folder = os.path.join(base, split, state)
        for fname in _list_images(folder):
            stem = os.path.splitext(fname)[0]
            mask_path = None
            if label == 1:
                mask_path = os.path.join(base, "ground_truth", state, stem + ".png")
                if not os.path.exists(mask_path):
                    raise FileNotFoundError(mask_path)
            samples.append(Sample(f"{split}/{state}/{stem}", os.path.join(folder, fname), label, mask_path))
    return samples


def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def patch_mask_grid(sample: Sample, grid: int) -> np.ndarray:
    """(grid, grid) bool: 각 patch 영역에 GT 결함 픽셀이 하나라도 있는지 (보고용 진단에만 사용)."""
    if sample.mask_path is None:
        return np.zeros((grid, grid), dtype=bool)
    m = np.asarray(Image.open(sample.mask_path).convert("L")) > 127
    ys = np.linspace(0, m.shape[0], grid + 1).astype(int)
    xs = np.linspace(0, m.shape[1], grid + 1).astype(int)
    return np.array([[m[ys[r]:ys[r + 1], xs[c]:xs[c + 1]].any() for c in range(grid)] for r in range(grid)])


def load_mask(sample: Sample, size_hw=config.EVAL_MASK_SIZE) -> np.ndarray:
    """정상은 0 마스크. size_hw로 nearest 리사이즈한 bool 배열."""
    h, w = size_hw
    if sample.mask_path is None:
        return np.zeros((h, w), dtype=bool)
    m = Image.open(sample.mask_path).convert("L").resize((w, h), Image.NEAREST)
    return np.asarray(m) > 127
