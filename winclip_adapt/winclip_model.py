"""WinCLIP 본체 (open_clip 기반).

anomalib 1.x WinCLIP(Apache-2.0)의 계산 방식을 따릅니다.
- window embedding: 이미지를 잘라서 다시 넣지 않고, ViT 입력 token 중 window에 속한
  patch token + class token만 골라 transformer를 한 번 더 통과시킵니다.
- zero-shot map: [이미지 전체 점수, small window 점수, mid window 점수]의 patch별 조화평균.
- window 점수 → patch 점수: 그 patch를 덮는 모든 window 점수의 조화평균.

밖으로 꺼내는 값 (WinCLIPFeatures):
- image_emb  (B, D)          이미지 전체 embedding (정규화됨)
- window_emb {k: (B, Nk, D)} 스케일별 window embedding (정규화됨)
- patch_emb  (B, P, W)       patch-level token (정규화됨, text와 비교하지 않음)
- text_emb   (2, D)          [정상, 결함] text embedding (정규화됨)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

import wc_config as config

# ---- WinCLIP 원래 프롬프트 (상태 단어 x 템플릿) ----
NORMAL_STATES = [
    "{}", "flawless {}", "perfect {}", "unblemished {}",
    "{} without flaw", "{} without defect", "{} without damage",
]
ANOMALOUS_STATES = ["damaged {}", "{} with flaw", "{} with defect", "{} with damage"]
TEMPLATES = [
    "a cropped photo of the {}.", "a close-up photo of a {}.", "a close-up photo of the {}.",
    "a bright photo of a {}.", "a bright photo of the {}.", "a dark photo of the {}.",
    "a dark photo of a {}.", "a jpeg corrupted photo of the {}.", "a jpeg corrupted photo of a {}.",
    "a blurry photo of the {}.", "a blurry photo of a {}.", "a photo of a {}.", "a photo of the {}.",
    "a photo of a small {}.", "a photo of the small {}.", "a photo of a large {}.",
    "a photo of the large {}.", "a photo of the {} for visual inspection.",
    "a photo of a {} for visual inspection.", "a photo of the {} for anomaly detection.",
    "a photo of a {} for anomaly detection.",
]


def build_prompts(object_name: str):
    normal = [t.format(s.format(object_name)) for s in NORMAL_STATES for t in TEMPLATES]
    anomalous = [t.format(s.format(object_name)) for s in ANOMALOUS_STATES for t in TEMPLATES]
    return normal, anomalous


def make_window_masks(grid: int, k: int) -> torch.Tensor:
    """(N, k*k) — 각 window에 속한 patch index (row-major, stride 1)."""
    idx = torch.arange(grid * grid).view(grid, grid)
    wins = idx.unfold(0, k, 1).unfold(1, k, 1)  # (g-k+1, g-k+1, k, k)
    return wins.reshape(-1, k * k)


def harmonic_aggregate(window_scores: torch.Tensor, masks: torch.Tensor, grid: int) -> torch.Tensor:
    """window 점수 (B, N) → patch 점수 (B, grid, grid). 덮는 window들의 조화평균."""
    b = window_scores.shape[0]
    p = grid * grid
    inv = 1.0 / window_scores.clamp_min(1e-6)
    sums = torch.zeros(b, p, device=window_scores.device, dtype=window_scores.dtype)
    counts = torch.zeros(p, device=window_scores.device, dtype=window_scores.dtype)
    flat = masks.reshape(-1).to(window_scores.device)
    sums.index_add_(1, flat, inv.repeat_interleave(masks.shape[1], dim=1))
    counts.index_add_(0, flat, torch.ones_like(flat, dtype=window_scores.dtype))
    return (counts / sums).view(b, grid, grid)


@dataclass
class WinCLIPFeatures:
    image_emb: torch.Tensor
    window_emb: Dict[int, torch.Tensor]
    patch_emb: torch.Tensor


class WinCLIP:
    def __init__(self, object_name: str = config.OBJECT_NAME, device: str = config.DEVICE,
                 scales: Sequence[int] = config.WINDOW_SCALES):
        import open_clip

        self.device = device
        self.clip, _, _ = open_clip.create_model_and_transforms(config.BACKBONE, pretrained=config.PRETRAINED)
        self.clip.to(device).eval()
        self.tokenizer = open_clip.get_tokenizer(config.BACKBONE)
        visual = self.clip.visual
        assert visual.pool_type == "tok" and visual.attn_pool is None, "class token pooling 가정"
        self.grid = visual.grid_size[0]
        self.scales = tuple(scales)
        self.masks = {k: make_window_masks(self.grid, k).to(device) for k in self.scales}
        self.transform = T.Compose([
            T.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE), interpolation=T.InterpolationMode.BICUBIC,
                     antialias=True),
            T.ToTensor(),
            T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])
        self.text_emb = self.encode_text(object_name)
        self.object_name = object_name
        self._text_cache = {object_name: self.text_emb}

    def use_object(self, object_name: str):
        """여러 카테고리를 한 모델로: 물체 이름별 text embedding으로 바꿔 끼움 (처음 한 번만 계산)."""
        if object_name not in self._text_cache:
            self._text_cache[object_name] = self.encode_text(object_name)
        self.text_emb = self._text_cache[object_name]
        self.object_name = object_name

    # ---- text ----
    @torch.no_grad()
    def encode_text(self, object_name: str) -> torch.Tensor:
        """[정상, 결함] (2, D). 프롬프트별 정규화 → 평균 → 다시 정규화."""
        out = []
        for prompts in build_prompts(object_name):
            emb = self.clip.encode_text(self.tokenizer(prompts).to(self.device))
            emb = F.normalize(emb, dim=-1).mean(dim=0)
            out.append(F.normalize(emb, dim=-1))
        return torch.stack(out)

    # ---- image ----
    def preprocess(self, images: List[Image.Image]) -> torch.Tensor:
        return torch.stack([self.transform(im) for im in images]).to(self.device)

    @torch.no_grad()
    def encode_images(self, batch: torch.Tensor) -> WinCLIPFeatures:
        v = self.clip.visual
        # ln_pre 이전 token (class + patch, 위치 embedding 포함)
        x = v.conv1(batch).flatten(2).transpose(1, 2)
        cls = v.class_embedding.to(x.dtype).view(1, 1, -1).expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls, x], dim=1) + v.positional_embedding.to(x.dtype)

        # 전체 이미지
        h = v.transformer(v.ln_pre(tokens))
        h = v.ln_post(h)
        image_emb = F.normalize(h[:, 0] @ v.proj, dim=-1)
        patch_emb = F.normalize(h[:, 1:], dim=-1)

        # window: class token + window patch token만 넣음
        window_emb = {}
        b = tokens.shape[0]
        for k, masks in self.masks.items():
            n = masks.shape[0]
            sel = torch.cat([torch.zeros(n, 1, dtype=masks.dtype, device=masks.device), masks + 1], dim=1)
            win = tokens[:, sel]                       # (B, N, 1+k*k, W)
            win = win.reshape(b * n, sel.shape[1], -1)
            w = v.ln_post(v.transformer(v.ln_pre(win))[:, 0]) @ v.proj
            window_emb[k] = F.normalize(w, dim=-1).view(b, n, -1)
        return WinCLIPFeatures(image_emb, window_emb, patch_emb)

    # ---- zero-shot 점수 ----
    def text_scores(self, emb: torch.Tensor) -> torch.Tensor:
        """embedding (..., D) → 결함 확률 (...)."""
        logits = emb @ self.text_emb.T / config.TEMPERATURE
        return logits.softmax(dim=-1)[..., 1]

    def zero_shot(self, feats: WinCLIPFeatures):
        """반환: global 점수 (B,), 스케일별 S_text patch map {k: (B,g,g)}, zero-shot patch map (B,g,g)."""
        g = self.grid
        global_score = self.text_scores(feats.image_emb)
        scale_maps = {k: harmonic_aggregate(self.text_scores(feats.window_emb[k]), self.masks[k], g)
                      for k in self.scales}
        stack = [global_score.view(-1, 1, 1).expand(-1, g, g)] + list(scale_maps.values())
        zs_map = len(stack) / (1.0 / torch.stack(stack).clamp_min(1e-6)).sum(dim=0)
        return global_score, scale_maps, zs_map


def upsample(patch_map: torch.Tensor, size_hw) -> torch.Tensor:
    """(B,g,g) → (B,H,W) bilinear."""
    return F.interpolate(patch_map.unsqueeze(1), size=size_hw, mode="bilinear", align_corners=False).squeeze(1)


def image_score(global_score: torch.Tensor, pixel_map: torch.Tensor, mode: str = config.IMAGE_SCORE_MODE):
    m = pixel_map.flatten(1).amax(dim=1)
    if mode == "map_max":
        return m
    if mode == "global":
        return global_score
    if mode == "mean":
        return (global_score + m) / 2
    raise ValueError(mode)
