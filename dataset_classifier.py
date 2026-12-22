import os
import random
import argparse
from glob import glob
from pathlib import Path
from functools import lru_cache
from typing import Dict, List, Tuple

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image


IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".JPG", ".JPEG")
# 라벨 순서 = 클래스 인덱스. 뒤에 추가만 하고 기존 순서는 바꾸지 말 것
# (바꾸면 기존 체크포인트의 fc 출력과 의미가 어긋난다).
SOURCE_LABELS = ("visa", "ds-mvtec", "mvtec3d", "realiad")


def list_images_recursive(root: str) -> List[str]:
    root = os.path.expanduser(root)
    if not os.path.exists(root):
        return []
    files = []
    for ext in IMG_EXTS:
        files.extend(glob(os.path.join(root, "**", f"*{ext}"), recursive=True))
    files = sorted(set(files))
    return files


class SimpleImageDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int]], img_size=224):
        self.samples = samples
        self.tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.tf(img), label


def build_samples(visa_root, dsmvtec_root, mvtec3d_root, realiad_root=None, max_per_class=None):
    visa_imgs = [p for p in list_images_recursive(visa_root)
                 if "/ground_truth/" not in p and ("/train/" in p or "/test/" in p)]
    dsmvtec_imgs = [p for p in list_images_recursive(dsmvtec_root) if "/image/" in p]

    # For mvtec3d, prefer rgb folders used by M3DM (rgb subfolders), else recursive
    mvtec3d_imgs = []
    if os.path.exists(mvtec3d_root):
        # try common pattern
        mvtec3d_imgs = glob(os.path.join(mvtec3d_root, "**", "rgb", "*.png"), recursive=True)
        if not mvtec3d_imgs:
            mvtec3d_imgs = list_images_recursive(mvtec3d_root)

    # ★ Real-IAD 는 반드시 .jpg 만 쓴다 ★
    #   NG 폴더에 GT 마스크 .png 가 이미지와 같은 이름으로 나란히 들어 있다.
    #   (예: audiojack 이미지 5050장 / 마스크 1296장)
    #   list_images_recursive 는 .png 도 긁어오므로, 그대로 쓰면 검은 마스크 이미지를
    #   'realiad' 클래스로 학습하게 되어 분류기가 망가진다.
    realiad_imgs = []
    if realiad_root and os.path.exists(realiad_root):
        realiad_imgs = sorted(glob(os.path.join(realiad_root, "**", "*.jpg"), recursive=True))

    # label mapping: SOURCE_LABELS 순서와 반드시 일치해야 한다
    #   0=visa, 1=ds-mvtec, 2=mvtec3d, 3=realiad
    groups = [visa_imgs, dsmvtec_imgs, mvtec3d_imgs, realiad_imgs]
    assert len(groups) == len(SOURCE_LABELS), \
        f"그룹 수({len(groups)})와 SOURCE_LABELS({len(SOURCE_LABELS)})가 다릅니다"
    for name, imgs in zip(SOURCE_LABELS, groups):
        print(f"  [{name:9s}] {len(imgs):6d}장")
    samples = []
    for label, imgs in enumerate(groups):
        if not imgs:
            continue
        imgs_sorted = sorted(imgs)
        if max_per_class and len(imgs_sorted) > max_per_class:
            imgs_sorted = random.Random(42 + label).sample(imgs_sorted, max_per_class)
        samples += [(p, label) for p in imgs_sorted]

    random.shuffle(samples)
    return samples


def make_model(num_classes=3, pretrained=True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_feats = model.fc.in_features
    model.fc = nn.Linear(in_feats, num_classes)
    return model


@lru_cache(maxsize=4)
def _load_source_model(checkpoint_path: str, device: str):
    """Load once per (checkpoint, device) for cheap router calls."""
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"dataset source checkpoint not found: {checkpoint_path}")
    resolved_device = device if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(checkpoint_path, map_location=resolved_device, weights_only=False)
    state = checkpoint.get("model_state", checkpoint)
    args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    labels = tuple(checkpoint.get("labels", SOURCE_LABELS)) if isinstance(checkpoint, dict) else SOURCE_LABELS
    img_size = int(args.get("img_size", 224))
    model = make_model(num_classes=len(labels), pretrained=False)
    model.load_state_dict(state)
    model.to(resolved_device).eval()
    return model, labels, img_size, resolved_device


def predict_source(image_path: str, checkpoint_path: str, device: str = "cuda:0") -> Dict[str, object]:
    """Classify an RGB image as VisA, DS-MVTec, or MVTec3D."""
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"image not found: {image_path}")
    model, labels, img_size, resolved_device = _load_source_model(os.path.abspath(checkpoint_path), device)
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    with Image.open(image_path) as image:
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(resolved_device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu()
    index = int(probabilities.argmax().item())
    return {
        "source": labels[index],
        "confidence": float(probabilities[index].item()),
        "probabilities": {label: float(probabilities[i].item()) for i, label in enumerate(labels)},
    }


def train(args):
    samples = build_samples(args.visa_root, args.dsmvtec_root, args.mvtec3d_root,
                            args.realiad_root, args.max_per_class)
    if not samples:
        raise RuntimeError("No images found for any dataset roots. Check paths.")

    # 클래스가 하나라도 비면 라벨 인덱스가 밀려 조용히 잘못 학습된다. 미리 막는다.
    present = sorted({lbl for _p, lbl in samples})
    missing = [SOURCE_LABELS[i] for i in range(len(SOURCE_LABELS)) if i not in present]
    assert not missing, f"이미지를 못 찾은 클래스가 있습니다: {missing}. 루트 경로를 확인하세요."

    # split
    n = len(samples)
    split = int(n * (1.0 - args.val_ratio))
    train_samps = samples[:split]
    val_samps = samples[split:]

    train_ds = SimpleImageDataset(train_samps, img_size=args.img_size)
    val_ds = SimpleImageDataset(val_samps, img_size=args.img_size)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    # num_classes 를 하드코딩하지 않는다. 라벨을 늘렸는데 여기가 3으로 남아 있으면
    # Real-IAD(라벨 3) 샘플에서 CUDA assert 로 죽는다.
    model = make_model(num_classes=len(SOURCE_LABELS), pretrained=args.pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    saved_on_train_perfect = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_sum += float(loss.item()) * xb.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == yb).sum().item())
            total += xb.size(0)

        train_loss = loss_sum / max(1, total)
        train_acc = correct / max(1, total)

        # validation
        model.eval()
        v_total, v_correct = 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                preds = logits.argmax(dim=1)
                v_correct += int((preds == yb).sum().item())
                v_total += xb.size(0)
        val_acc = v_correct / max(1, v_total)

        print(f"Epoch {epoch}/{args.epochs}  train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_acc={val_acc:.4f}")

        # val 정확도가 갱신될 때마다 저장한다.
        # (원래는 train_acc 가 1.0 에 닿을 때만 저장했는데, 한 번도 안 닿으면
        #  학습을 다 돌고도 체크포인트가 안 남는다.)
        out = args.out_ckpt or os.path.join(os.getcwd(), "dataset_source_cls.pt")
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save({"model_state": model.state_dict(), "args": vars(args),
                        "labels": list(SOURCE_LABELS), "val_acc": val_acc,
                        "epoch": epoch}, out)
            print(f"  -> saved (best val_acc={val_acc:.4f}) {out}")
        if (train_acc >= 1.0 - 1e-12) and (not saved_on_train_perfect):
            saved_on_train_perfect = True
            print(f"  (train_acc 1.0 도달, epoch {epoch})")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--visa_root", type=str, default=os.environ.get("VISA_ROOT", "/opt/agentic-visual-inspection/external/VisA_pytorch/1cls"))
    p.add_argument("--dsmvtec_root", type=str, default=os.environ.get("DS_MVTEC_ROOT", "/opt/agentic-visual-inspection/data/DS-MVTec"))
    p.add_argument("--mvtec3d_root", type=str, default=os.environ.get("M3DM_ROOT", "/opt/agentic-visual-inspection/data/mvtec"))
    p.add_argument("--realiad_root", type=str,
                   default=os.environ.get("REALIAD_ROOT", "/opt/agentic-visual-inspection/data/Real-IAD/realiad_512"))
    p.add_argument("--out_ckpt", type=str, default=None)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--max_per_class", type=int, default=1000)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--pretrained", action="store_true", help="use pretrained backbone")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print("Using roots:\n VISA:\t", args.visa_root, "\n DS-MVTec:\t", args.dsmvtec_root,
          "\n MVTec3D:\t", args.mvtec3d_root, "\n Real-IAD:\t", args.realiad_root)
    train(args)
