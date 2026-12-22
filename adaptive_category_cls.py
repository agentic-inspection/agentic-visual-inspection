import os
import json
import argparse
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torchvision import models
from category_dataset import discover_classes, get_dataloader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MANY_EXCLUDED_CATEGORIES = [
    "bottle__broken_large", "bottle__contamination",
    "cable__cable_swap", "cable__cut_inner_insulation", "cable__missing_wire",
    "capsule__crack", "capsule__faulty_imprint",
    "carpet__hole", "carpet__metal_contamination",
    "grid__broken", "grid__thread",
    "hazelnut__crack", "hazelnut__hole",
    "leather__cut", "leather__glue",
    "metal_nut__bent", "metal_nut__scratch",
    "pill__contamination", "pill__crack", "pill__faulty_imprint",
    "screw__manipulated_front", "screw__thread_top",
    "tile__crack", "tile__oil",
    "toothbrush__defective",
    "transistor__cut_lead", "transistor__damaged_case",
    "wood__hole", "wood__scratch",
    "zipper__broken_teeth", "zipper__split_teeth", "zipper__squeezed_teeth",
]
DEFAULT_DATASET_PATH = os.environ.get("DS_MVTEC_ROOT", "/opt/agentic-visual-inspection/data/DS-MVTec")
DEFAULT_SAVE_DIR = os.environ.get("DS_MVTEC_MODEL_DIR", os.path.join(BASE_DIR, "checkpoints", "dsmvtec_cls"))

_CATEGORY_CACHE = {
    "model": None,
    "tf": None,
    "idx_to_class": None,
    "device": None,
    "ckpt_path": None,
    "ckpt_mtime": None,
    "meta_mtime": None,
    "meta_path": None,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_path", type=str, default=DEFAULT_DATASET_PATH)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=5e-4, help="classifier head learning rate")
    p.add_argument("--backbone_lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--backbone", choices=["resnet18", "resnet50"], default="resnet50")
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--device", type=str, default="cuda:7")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_dir", type=str, default=DEFAULT_SAVE_DIR)
    p.add_argument("--ckpt_name", type=str, default="dsmvtec_defect_cls.pt")
    p.add_argument("--meta_name", type=str, default="meta.json")
    p.add_argument("--categories", type=str, default=None,
                   help="콤마 구분 카테고리. 없으면 meta.json 또는 기본 초기 카테고리 사용")
    p.add_argument("--exclude_categories", type=str, default=None,
                   help="초기 학습에서 제외할 카테고리. 예: fryum,macaroni1,macaroni2")
    p.add_argument("--exclude_preset", choices=["none", "many"], default="none",
                   help="many: 객체별로 고르게 선택한 결함 32개를 초기 학습에서 제외")
    p.add_argument("--init_mode", action="store_true",
                   help="초기 학습 모드. exclude_categories를 반영해서 학습")
    p.add_argument("--adaptive_add_category", type=str, default=None,
                   help="적응학습 시 새로 추가할 카테고리명")
    p.add_argument("--buffer_dir", type=str, default=None, help="신규 클래스 사용자 이미지 폴더")
    p.add_argument("--infer_image", type=str, default=None)
    p.add_argument("--ckpt_path", type=str, default=None)
    p.add_argument("--meta_path", type=str, default=None)
    p.add_argument("--ood_threshold", type=float, default=0.80,
                   help="max softmax confidence가 이 값보다 작으면 unseen 판정")
    return p.parse_args()


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(num_classes: int, pretrained: bool = True, backbone: str = "resnet50"):
    if backbone == "resnet50":
        try:
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            model = models.resnet50(weights=weights)
        except AttributeError:
            model = models.resnet50(pretrained=pretrained)
    elif backbone == "resnet18":
        try:
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            model = models.resnet18(weights=weights)
        except AttributeError:
            model = models.resnet18(pretrained=pretrained)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def save_meta(save_dir: str, categories: List[str], ood_threshold: float = 0.80, backbone: str = "resnet50", img_size: int = 224,
              unknown_sources=None):
    os.makedirs(save_dir, exist_ok=True)
    meta = {
        "categories": list(categories),
        "class_to_idx": {c: i for i, c in enumerate(categories)},
        "idx_to_class": {i: c for i, c in enumerate(categories)},
        "ood_threshold": float(ood_threshold),
        "backbone": backbone,
        "img_size": int(img_size),
        "unknown_sources": unknown_sources or {},
    }
    with open(os.path.join(save_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


def load_meta(meta_path: str):
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    idx_to_class = {}
    for k, v in meta.get("idx_to_class", {}).items():
        idx_to_class[int(k)] = v

    categories = meta.get("categories", [])
    ood_threshold = float(meta.get("ood_threshold", 0.80))
    if not categories:
        raise RuntimeError(f"meta에 categories가 없습니다: {meta_path}")
    return categories, idx_to_class, ood_threshold


def resolve_categories(args) -> List[str]:
    meta_path = args.meta_path or os.path.join(args.save_dir, args.meta_name)

    if args.categories:
        categories = [c.strip().lower() for c in args.categories.split(",") if c.strip()]
    elif args.init_mode:
        # Initial training must always start from the current dataset, not stale meta.json.
        categories = discover_classes(args.dataset_path)
    elif os.path.exists(meta_path):
        categories, _, _ = load_meta(meta_path)
    else:
        categories = discover_classes(args.dataset_path)

    if args.init_mode:
        excluded = set(MANY_EXCLUDED_CATEGORIES if args.exclude_preset == "many" else [])
        if args.exclude_categories:
            excluded.update(c.strip().lower() for c in args.exclude_categories.split(",") if c.strip())
        unknown_names = excluded.difference(categories)
        if unknown_names:
            raise ValueError(f"DS-MVTec에 없는 제외 클래스: {sorted(unknown_names)}")
        categories = [c for c in categories if c not in excluded]
        if excluded:
            print(f"미학습 제외 클래스 ({len(excluded)}개): {sorted(excluded)}")

    if args.adaptive_add_category:
        new_cat = args.adaptive_add_category.strip()
        if new_cat and new_cat not in categories:
            categories.append(new_cat)

    if not categories:
        raise RuntimeError("학습 대상 categories가 비어 있습니다.")
    return categories


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    for imgs, labels, _ in tqdm(loader, desc="Train", leave=False):
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(imgs)
        loss = criterion(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += float(loss.item()) * imgs.size(0)
        preds = torch.argmax(logits, dim=1)
        total_correct += int((preds == labels).sum().item())
        total += int(imgs.size(0))
    return total_loss / max(1, total), total_correct / max(1, total)


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes, desc="Eval"):
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    conf = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for imgs, labels, _ in tqdm(loader, desc=desc, leave=False):
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(imgs)
        loss = criterion(logits, labels)
        total_loss += float(loss.item()) * imgs.size(0)
        preds = torch.argmax(logits, dim=1)
        total_correct += int((preds == labels).sum().item())
        total += int(imgs.size(0))
        for t, p in zip(labels.view(-1), preds.view(-1)):
            conf[int(t.item()), int(p.item())] += 1
    return total_loss / max(1, total), total_correct / max(1, total), conf


def print_split_stats(ds, name="train"):
    per_class = {c: 0 for c in ds.categories}
    for y in ds.labels:
        per_class[ds.idx_to_class[int(y)]] += 1
    total = sum(per_class.values())
    print(f"{name} samples: {total}")
    for c in ds.categories:
        print(f"  - {c}: {per_class[c]}")


def _get_transform(img_size: int = 224):
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def _load_category_model(ckpt_path: str, meta_path: str, device: str, img_size: int = 224):
    global _CATEGORY_CACHE
    if (_CATEGORY_CACHE["model"] is not None
        and _CATEGORY_CACHE["ckpt_path"] == ckpt_path
        and _CATEGORY_CACHE["meta_path"] == meta_path
        and _CATEGORY_CACHE["device"] == device
        and _CATEGORY_CACHE["ckpt_mtime"] == os.path.getmtime(ckpt_path)
        and _CATEGORY_CACHE["meta_mtime"] == os.path.getmtime(meta_path)):
        return

    categories, idx_to_class, _ = load_meta(meta_path)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    backbone = ckpt_args.get("backbone", "resnet18")
    model = build_model(num_classes=len(categories), pretrained=False, backbone=backbone)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=True)
    model.eval()

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    _CATEGORY_CACHE["model"] = model
    _CATEGORY_CACHE["tf"] = _get_transform(img_size=img_size)
    _CATEGORY_CACHE["idx_to_class"] = idx_to_class
    _CATEGORY_CACHE["device"] = device
    _CATEGORY_CACHE["ckpt_path"] = ckpt_path
    _CATEGORY_CACHE["meta_path"] = meta_path
    _CATEGORY_CACHE["ckpt_mtime"] = os.path.getmtime(ckpt_path)
    _CATEGORY_CACHE["meta_mtime"] = os.path.getmtime(meta_path)


@torch.no_grad()
def predict_category(image_path: str,
                     device: str = "cuda",
                     ckpt_path: str = os.path.join(DEFAULT_SAVE_DIR, "dsmvtec_defect_cls.pt"),
                     meta_path: str = os.path.join(DEFAULT_SAVE_DIR, "meta.json"),
                     img_size: int = 224,
                     ood_threshold: float = None):
    _load_category_model(ckpt_path=ckpt_path, meta_path=meta_path, device=device, img_size=img_size)

    from PIL import Image
    import torch.nn.functional as F

    categories, idx_to_class, meta_ood_thr = load_meta(meta_path)
    threshold = float(meta_ood_thr if ood_threshold is None else ood_threshold)

    model = _CATEGORY_CACHE["model"]
    tf = _CATEGORY_CACHE["tf"]
    img = Image.open(image_path).convert("RGB")
    x = tf(img).unsqueeze(0).to(next(model.parameters()).device)

    logits = model(x)
    probs = F.softmax(logits, dim=1)
    conf, pred_idx = probs.max(dim=1)
    pred_idx = int(pred_idx.item())
    conf = float(conf.item())
    pred_cat = idx_to_class.get(pred_idx, str(pred_idx))
    explicit_unknown = pred_cat.endswith("__unknown")
    is_unseen = explicit_unknown or conf < threshold
    final_cat = "unknown" if is_unseen else pred_cat
    return final_cat, conf, pred_cat, is_unseen, threshold


def main():
    args = parse_args()

    if args.infer_image is not None:
        ckpt_path = args.ckpt_path or os.path.join(args.save_dir, args.ckpt_name)
        meta_path = args.meta_path or os.path.join(args.save_dir, args.meta_name)
        cat, conf, raw_cat, is_unseen, thr = predict_category(
            image_path=args.infer_image,
            device=args.device,
            ckpt_path=ckpt_path,
            meta_path=meta_path,
            img_size=args.img_size,
            ood_threshold=args.ood_threshold,
        )
        out = {
            "category": cat,
            "raw_category": raw_cat,
            "confidence": conf,
            "is_unseen": is_unseen,
            "ood_threshold": thr,
            "image_path": args.infer_image,
        }
        print(json.dumps(out, ensure_ascii=False))
        return

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    categories = resolve_categories(args)
    meta_path = args.meta_path or os.path.join(args.save_dir, args.meta_name)
    unknown_sources = {}
    if args.init_mode and args.exclude_preset == "many":
        for source in MANY_EXCLUDED_CATEGORIES:
            obj = source.split("__", 1)[0]
            unknown_sources.setdefault(f"{obj}__unknown", []).append(source)
        categories.extend(c for c in sorted(unknown_sources) if c not in categories)
    elif os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                unknown_sources = json.load(f).get("unknown_sources", {})
        except Exception:
            unknown_sources = {}
    if args.adaptive_add_category:
        new_name = args.adaptive_add_category.strip().lower()
        for unknown_name in list(unknown_sources):
            unknown_sources[unknown_name] = [x for x in unknown_sources[unknown_name] if x != new_name]
            if not unknown_sources[unknown_name]:
                unknown_sources.pop(unknown_name)
                if unknown_name in categories:
                    categories.remove(unknown_name)
    print(f"학습 출력 클래스: {len(categories)}개 (known + 객체별 unknown exposure)")
    if unknown_sources:
        print(f"Unknown exposure 그룹: {json.dumps(unknown_sources, ensure_ascii=False)}")

    extra_samples = None
    if args.adaptive_add_category and args.buffer_dir:
        from category_dataset import IMAGE_EXTENSIONS
        buffer_path = os.path.abspath(args.buffer_dir)
        buffered = [os.path.join(buffer_path, f) for f in sorted(os.listdir(buffer_path))
                    if os.path.isfile(os.path.join(buffer_path, f)) and os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS]
        if buffered:
            extra_samples = {args.adaptive_add_category.strip().lower(): buffered}

    train_loader, train_ds = get_dataloader(
        categories=categories,
        split="train",
        img_size=args.img_size,
        dataset_path=args.dataset_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        extra_samples=extra_samples,
        balance_classes=True,
        class_sources=unknown_sources,
    )
    test_loader, test_ds = get_dataloader(
        categories=categories,
        split="test",
        img_size=args.img_size,
        dataset_path=args.dataset_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        extra_samples=extra_samples,
        class_sources=unknown_sources,
    )

    print_split_stats(train_ds, "train")
    print_split_stats(test_ds, "test")

    model = build_model(num_classes=len(categories), pretrained=True, backbone=args.backbone).to(device)
    ckpt_path = os.path.join(args.save_dir, args.ckpt_name)
    if args.adaptive_add_category and os.path.exists(ckpt_path):
        old_ckpt = torch.load(ckpt_path, map_location="cpu")
        old_args = old_ckpt.get("args", {})
        old_backbone = old_args.get("backbone", "resnet18")
        old_categories = old_ckpt.get("categories", [])
        if old_backbone == args.backbone and old_categories:
            old_state = old_ckpt.get("model", old_ckpt)
            feature_state = {k: v for k, v in old_state.items() if not k.startswith("fc.")}
            model.load_state_dict(feature_state, strict=False)
            with torch.no_grad():
                for old_idx, name in enumerate(old_categories):
                    if name in categories:
                        new_idx = categories.index(name)
                        model.fc.weight[new_idx].copy_(old_state["fc.weight"][old_idx])
                        model.fc.bias[new_idx].copy_(old_state["fc.bias"][old_idx])
            print(f"Warm-start: 기존 {len(old_categories)}개 클래스 가중치를 유지하고 출력층을 확장합니다.")
        else:
            print(f"[WARN] 기존 checkpoint backbone({old_backbone})과 요청 backbone({args.backbone})이 달라 ImageNet 초기값을 사용합니다.")
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    head_params = list(model.fc.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": args.backbone_lr},
        {"params": head_params, "lr": args.lr},
    ], weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-6)

    # Metadata is committed only together with an improved checkpoint.
    # A failed/OOM run therefore leaves the previous working pair untouched.
    best = {"acc": -1.0, "loss": 1e9}

    for ep in range(args.epochs):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        te_loss, te_acc, conf = evaluate(model, test_loader, criterion, device, num_classes=len(categories), desc="Test")
        recalls = conf.diag().float() / conf.sum(dim=1).clamp(min=1).float()
        balanced_acc = float(recalls.mean().item())
        scheduler.step()
        print(
            f"[Epoch {ep+1:03d}/{args.epochs:03d}] "
            f"train_loss={tr_loss:.6f}, train_acc={tr_acc*100:.2f}% | "
            f"test_loss={te_loss:.6f}, test_acc={te_acc*100:.2f}%, "
            f"balanced_acc={balanced_acc*100:.2f}%"
        )
        improved = (te_acc > best["acc"]) or (abs(te_acc - best["acc"]) < 1e-12 and te_loss < best["loss"])
        if improved:
            best["acc"] = te_acc
            best["loss"] = te_loss
            checkpoint_data = {
                "model": model.state_dict(),
                "categories": categories,
                "args": vars(args),
                "best_test_acc": best["acc"],
                "best_test_loss": best["loss"],
            }
            tmp_ckpt = ckpt_path + ".tmp"
            torch.save(checkpoint_data, tmp_ckpt)
            os.replace(tmp_ckpt, ckpt_path)
            save_meta(args.save_dir, categories, ood_threshold=args.ood_threshold,
                      backbone=args.backbone, img_size=args.img_size,
                      unknown_sources=unknown_sources)
            print(f"Saved best checkpoint + meta: {ckpt_path}")

    print(f"Done. Best test acc={best['acc']*100:.2f}%")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Meta: {os.path.join(args.save_dir, 'meta.json')}")


if __name__ == "__main__":
    main()
