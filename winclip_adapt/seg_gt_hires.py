"""2단계-b: 고해상도 가지 (카테고리별). WinCLIP이 '어디쯤'을, 원본을 촘촘히 보는 CNN이 '테두리'를 맡음.

구조
- 사전 정보(prior, 15×15): 2단계 head(full, 고정)의 logit + 히트맵 3장(S_final·S_text·S_visual)
  → 히트맵을 쓰므로 적응형 메모리가 바뀌면 결과도 따라 바뀜
- 고해상도: 원본을 448×448로 squash (WinCLIP 240×240과 같은 방식이라 좌표가 맞음)
  ImageNet ResNet18(고정) layer1·2·3 = 112·56·28 해상도 특징
- decoder(학습): 28 → 56 → 112로 키우며 특징 + prior를 섞음
  최종 logit(112×112) = prior logit 업샘플 + decoder 보정값 (WinCLIP 예측에서 출발해 테두리만 다듬음)
학습·선택·평가 데이터와 목표 점수는 seg_gt_head.py와 같음 (seed0 분할, general/seed 히트맵 섞어 학습).

저장: outputs/seg_gt/heads/{cat}_hires.pt
실행: WINCLIP_CATEGORY=candle CUDA_VISIBLE_DEVICES=0 WINCLIP_DEVICE=cuda:0 python seg_gt_hires.py
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image

import wc_config as config
import wc_data as data_mod
from seg_gt_calib import MIN_AREA
from seg_gt_head import OUT, T_COARSE, T_GRID, Data, SegHead, mask_stats, objective

IMG = 448
OUT_RES = 112
EPOCHS = 150
EVAL_EVERY = 10
NORMALS_PER_EPOCH = 80
N_TRAIN_NORMALS = 300
# ResNet18 학습 범위: none(고정) / l3(layer3만) / all(전체). 사전학습 가중치에서 출발, 학습률은 decoder의 1/10
FINETUNE = os.environ.get("SEG_HIRES_FINETUNE", "none")
VARIANT = "hires" if FINETUNE == "none" else f"hires_ft_{FINETUNE}"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.GELU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.GELU())


class Backbone(nn.Module):
    """ImageNet ResNet18. finetune: none / l3 / all (BN 통계는 항상 고정: 배치가 작아서)."""

    def __init__(self, finetune: str = "none"):
        super().__init__()
        r = torchvision.models.resnet18()
        r.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth")))
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.l1, self.l2, self.l3 = r.layer1, r.layer2, r.layer3
        for p in self.parameters():
            p.requires_grad_(False)
        train_parts = {"none": [], "l3": [self.l3], "all": [self.stem, self.l1, self.l2, self.l3]}[finetune]
        for part in train_parts:
            for p in part.parameters():
                p.requires_grad_(True)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def forward(self, x):
        x = self.stem((x - MEAN.to(x.device)) / STD.to(x.device))
        f1 = self.l1(x)
        f2 = self.l2(f1)
        return f1, f2, self.l3(f2)


class HiresDecoder(nn.Module):
    def __init__(self, n_prior=4):
        super().__init__()
        self.r3, self.r2, self.r1 = nn.Conv2d(256, 64, 1), nn.Conv2d(128, 32, 1), nn.Conv2d(64, 32, 1)
        self.c3 = conv(64 + n_prior, 64)
        self.c2 = conv(64 + 32 + n_prior, 48)
        self.c1 = conv(48 + 32 + n_prior, 32)
        self.out = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)       # 처음에는 prior logit 그대로

    def forward(self, feats, prior):
        f1, f2, f3 = feats

        def up(x, ref):
            return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

        x = self.c3(torch.cat([self.r3(f3), up(prior, f3)], 1))
        x = self.c2(torch.cat([up(x, f2), self.r2(f2), up(prior, f2)], 1))
        x = self.c1(torch.cat([up(x, f1), self.r1(f1), up(prior, f1)], 1))
        return up(prior[:, :1], f1) + self.out(x)


class HiresData(Data):
    def __init__(self, cat):
        super().__init__(cat)
        paths = {s.image_id: s.image_path for sp in ("train", "test")
                 for s in data_mod.list_split(sp, category=cat)}
        self.train_good = self.train_good[:N_TRAIN_NORMALS]
        ids = self.train_bad + self.train_good + self.val + self.test
        self.img = {i: torch.from_numpy(np.asarray(
            data_mod.load_image(paths[i]).resize((IMG, IMG), Image.BILINEAR))).permute(2, 0, 1).contiguous()
            for i in ids}                                                  # uint8 (3, 448, 448)
        self.gt112 = {i: self._gt(i, (OUT_RES, OUT_RES)) for i in self.train_bad}

    def images(self, ids, dev):
        return torch.stack([self.img[i] for i in ids]).to(dev).float() / 255.0


def load_head(cat, dev):
    ck = torch.load(os.path.join(OUT, "heads", f"{cat}_full.pt"), weights_only=False)
    m = SegHead(ck["feat_dim"], ck["use_feat"], ck["use_map"]).to(dev)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def prior_of(head, feat, maps):
    with torch.no_grad():
        return torch.cat([head(feat, maps), maps], 1)          # (B, 4, 15, 15)


def predict(dec, bb, head, d: HiresData, ids, mem, dev, bs=16):
    out = []
    for s in range(0, len(ids), bs):
        b = ids[s:s + bs]
        with torch.no_grad():
            pr = prior_of(head, d.feats(b, dev), d.map_of(b, mem, dev))
            logit = dec(bb(d.images(b, dev)), pr)  # predict: torch.no_grad 안
            out.append(torch.sigmoid(F.interpolate(logit, size=tuple(d.hw), mode="bilinear",
                                                   align_corners=False))[:, 0].cpu().numpy())
    return np.concatenate(out)


def select(dec, bb, head, d, dev, ts, mas):
    labels = [i.startswith("test/bad") for i in d.val]
    gts = [d.gt_eval.get(i) for i in d.val]
    scores = []
    for mem in ("general", "seed"):
        probs = predict(dec, bb, head, d, d.val, mem, dev)
        scores.append({(t, ma): objective(mask_stats(probs, gts, labels, t, ma)) for t in ts for ma in mas})
    avg = {k: (scores[0][k] + scores[1][k]) / 2 for k in scores[0]}
    key = max(avg, key=avg.get)
    return avg[key], key


def main():
    cat, dev = config.CATEGORY, config.DEVICE
    t0 = time.time()
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    d = HiresData(cat)
    bb, head = Backbone(FINETUNE).to(dev), load_head(cat, dev)
    dec = HiresDecoder().to(dev)
    groups = [{"params": dec.parameters(), "lr": 1e-3}]
    bb_params = [p for p in bb.parameters() if p.requires_grad]
    if bb_params:
        groups.append({"params": bb_params, "lr": 1e-4})
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    best = (-1, None, None)
    for ep in range(1, EPOCHS + 1):
        dec.train()
        goods = [d.train_good[j] for j in torch.randperm(len(d.train_good), generator=gen)[:NORMALS_PER_EPOCH]]
        ids = d.train_bad + goods
        order = torch.randperm(len(ids), generator=gen)
        for s in range(0, len(ids), 16):
            b = [ids[j] for j in order[s:s + 16]]
            mem = "general" if torch.rand(1, generator=gen) < 0.5 else "seed"
            pr = prior_of(head, d.feats(b, dev), d.map_of(b, mem, dev))
            img = d.images(b, dev)
            tgt = torch.stack([d.gt112[i] if i in d.gt112 else torch.zeros(OUT_RES, OUT_RES) for i in b])[:, None].to(dev)
            # 같은 회전·뒤집기를 이미지·prior·목표에 함께 (모두 정사각형 격자)
            k = int(torch.randint(0, 4, (1,), generator=gen))
            flip = bool(torch.randint(0, 2, (1,), generator=gen))
            img, pr, tgt = [torch.flip(torch.rot90(x, k, (-2, -1)), (-1,)) if flip else torch.rot90(x, k, (-2, -1))
                            for x in (img, pr, tgt)]
            logit = dec(bb(img), pr)
            p = torch.sigmoid(logit)
            bce = F.binary_cross_entropy_with_logits(logit, tgt)
            inter = (p * tgt).sum((1, 2, 3))
            dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + tgt.sum((1, 2, 3)) + 1)
            loss = bce + dice.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if ep % EVAL_EVERY == 0:
            dec.eval()
            sc, _ = select(dec, bb, head, d, dev, T_COARSE, (0.0,))
            if sc > best[0]:
                best = (sc, ({k: v.detach().cpu().clone() for k, v in dec.state_dict().items()},
                             {k: v.detach().cpu().clone() for k, v in bb.state_dict().items()}), ep)
    dec.load_state_dict(best[1][0])
    bb.load_state_dict(best[1][1])
    dec.eval()
    val_score, (t, ma) = select(dec, bb, head, d, dev, T_GRID, MIN_AREA)

    rows = []
    labels = [i.startswith("test/bad") for i in d.test]
    gts = [d.gt_eval.get(i) for i in d.test]
    for mem in ("general", "seed"):
        probs = predict(dec, bb, head, d, d.test, mem, dev)
        r = mask_stats(probs, gts, labels, float(t), float(ma))
        rows.append({"category": cat, "variant": VARIANT, "memory": mem, **{k: round(v, 4) for k, v in r.items()},
                     "epoch": best[2], "t": float(t), "min_area": float(ma), "val_obj": round(val_score, 4)})
    torch.save({"state_dict": dec.state_dict(), "variant": VARIANT, "finetune": FINETUNE,
                "backbone_state_dict": bb.state_dict() if FINETUNE != "none" else None, "img_size": IMG, "out_res": OUT_RES,
                "t": float(t), "min_area": float(ma), "epoch": best[2], "category": cat,
                "head": f"{cat}_full.pt"}, os.path.join(OUT, "heads", f"{cat}_{VARIANT}.pt"))
    path = os.path.join(OUT, "head_eval", f"{cat}.json")
    old = [r for r in json.load(open(path)) if r["variant"] != VARIANT] if os.path.exists(path) else []
    with open(path, "w") as f:
        json.dump(old + rows, f, indent=1)
    print(f"[{cat} {VARIANT}] ep {best[2]} t {t} min_area {ma} | " +
          " | ".join(f"{r['memory']}: Dice {r['dice']:.3f} 조각 {r['n_comp']:.1f} 정상깨끗 {r['normal_clean']:.2f}"
                     for r in rows) + f" ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
