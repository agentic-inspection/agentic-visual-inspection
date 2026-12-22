"""DS-MVTec multi-class defect classification dataset utilities."""
from __future__ import annotations
from pathlib import Path
import random
from typing import Dict, Iterable, List, Optional, Sequence
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
NORMAL_NAMES = {"good", "normal", "ok", "none"}

def _images(directory: Path) -> List[Path]:
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS) if directory.is_dir() else []

def discover_dsmvtec_samples(dataset_path: str, include_normal: bool = True) -> Dict[str, Dict[str, List[str]]]:
    """Discover object/split/defect and split/class layouts."""
    root = Path(dataset_path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"DS-MVTec root not found: {root}. Set DS_MVTEC_ROOT or pass --dataset_path.")
    result: Dict[str, Dict[str, List[str]]] = {}
    def add(label: str, split: str, paths: Iterable[Path]):
        values = [str(p) for p in paths]
        if values: result.setdefault(label.lower(), {"train": [], "test": []})[split].extend(values)
    objects = sorted(p for p in root.iterdir() if p.is_dir())
    image_layout = any((p / "image").is_dir() for p in objects)
    object_split_layout = any((p / "train").is_dir() or (p / "test").is_dir() for p in objects)
    if image_layout:
        # Actual DS-MVTec layout: root/<object>/image/<defect>/*
        # Keep the full list in test; DSMVTecDefectDataset creates a stable 80/20 split.
        for obj in objects:
            image_dir = obj / "image"
            if not image_dir.is_dir():
                continue
            for defect in sorted(p for p in image_dir.iterdir() if p.is_dir()):
                if include_normal or defect.name.lower() not in NORMAL_NAMES:
                    add(f"{obj.name}__{defect.name}", "test", _images(defect))
    elif object_split_layout:
        for obj in objects:
            for split in ("train", "test"):
                split_dir = obj / split
                if not split_dir.is_dir(): continue
                for defect in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                    if include_normal or defect.name.lower() not in NORMAL_NAMES:
                        add(f"{obj.name}__{defect.name}", split, _images(defect))
    else:
        for split in ("train", "test"):
            split_dir = root / split
            if not split_dir.is_dir(): continue
            for cls in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                if include_normal or cls.name.lower() not in NORMAL_NAMES: add(cls.name, split, _images(cls))
    if not result: raise RuntimeError(f"No DS-MVTec images found below {root}")
    return result

def discover_classes(dataset_path: str, include_normal: bool = True) -> List[str]:
    return sorted(discover_dsmvtec_samples(dataset_path, include_normal).keys())

class DSMVTecDefectDataset(Dataset):
    def __init__(self, classes: Sequence[str], img_size: int, dataset_path: str, split: str,
                 extra_samples: Optional[Dict[str, Sequence[str]]] = None,
                 class_sources: Optional[Dict[str, Sequence[str]]] = None):
        if split not in {"train", "test"}: raise ValueError("split must be train or test")
        self.split, self.categories = split, [c.lower() for c in classes]
        self.class_to_idx = {c: i for i, c in enumerate(self.categories)}
        self.idx_to_class = {i: c for c, i in self.class_to_idx.items()}
        found = discover_dsmvtec_samples(dataset_path)
        self.img_paths, self.labels = [], []
        for cls in self.categories:
            source_names = list((class_sources or {}).get(cls, [cls]))
            paths = []
            for source_name in source_names:
                source = found.get(source_name, {})
                source_paths = list(source.get(split, []))
                if not source.get("train") and source.get("test"):
                    all_paths = list(source["test"])
                    random.Random(f"42:{source_name}").shuffle(all_paths)
                    cut = max(1, int(len(all_paths) * .8))
                    source_paths = all_paths[:cut] if split == "train" else (all_paths[cut:] or all_paths[-1:])
                paths.extend(source_paths)
            if extra_samples and cls in extra_samples:
                extra = sorted(str(Path(p).resolve()) for p in extra_samples[cls] if Path(p).is_file())
                cut = max(1, int(len(extra) * .8)) if extra else 0
                paths += extra[:cut] if split == "train" else extra[cut:]
            self.img_paths.extend(paths); self.labels.extend([self.class_to_idx[cls]] * len(paths))
        if not self.img_paths: raise RuntimeError(f"No samples for split={split}, classes={self.categories}")
        aug = [transforms.Resize((img_size, img_size))]
        if split == "train": aug += [
            transforms.RandomHorizontalFlip(p=.5),
            transforms.RandomRotation(5),
            transforms.RandomApply([transforms.ColorJitter(brightness=.1, contrast=.1, saturation=.05)], p=.3),
        ]
        aug += [transforms.ToTensor(), transforms.Normalize([.485,.456,.406], [.229,.224,.225])]
        self.tf_img = transforms.Compose(aug)
    def __len__(self): return len(self.img_paths)
    def __getitem__(self, idx):
        return self.tf_img(Image.open(self.img_paths[idx]).convert("RGB")), int(self.labels[idx]), self.img_paths[idx]

VisACategoryDataset = DSMVTecDefectDataset

def get_dataloader(categories, split, img_size=224, dataset_path="/opt/agentic-visual-inspection/data/DS-MVTec", batch_size=32,
                   num_workers=4, shuffle=True, extra_samples=None, balance_classes=False,
                   class_sources=None):
    ds = DSMVTecDefectDataset(categories, img_size, dataset_path, split, extra_samples, class_sources)
    sampler = None
    if split == "train" and balance_classes:
        from collections import Counter
        from torch.utils.data import WeightedRandomSampler
        counts = Counter(ds.labels)
        weights = [1.0 / counts[y] for y in ds.labels]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    return DataLoader(ds, batch_size=batch_size, shuffle=(shuffle and sampler is None) if split == "train" else False,
                      sampler=sampler, num_workers=num_workers, pin_memory=True,
                      persistent_workers=num_workers > 0), ds
