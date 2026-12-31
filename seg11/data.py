"""The 'developed data' of Tutorials 8/9 with segmentation masks: Penn-Fudan pedestrians and synthetic shapes.

Both use Tutorial 8's train/test split (20 % test, seed 42), as in Tutorial 9.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from seg11.utils import DATA_DIR

SHAPES_CLASSES = ["background", "circle", "square", "triangle"]
PF_CLASSES = ["background", "person"]


@dataclass
class SegSample:
    name: str
    image: np.ndarray            # (H, W, 3) uint8 RGB
    semantic: np.ndarray         # (H, W) int64 class id per pixel
    instances: np.ndarray        # (N, H, W) bool, one mask per object
    labels: np.ndarray           # (N,) class id of each instance (1..C-1)


@dataclass
class SegDataset:
    name: str
    class_names: list
    train: list = field(default_factory=list)
    test: list = field(default_factory=list)

    @property
    def num_classes(self):
        return len(self.class_names)


def train_test_split_files(file_names, test_ratio=0.2, seed=42):
    """Exactly Tutorial 8's split (src/datasets.py)."""
    files = sorted(file_names)
    random.Random(seed).shuffle(files)
    n_test = max(1, int(round(len(files) * test_ratio)))
    return sorted(files[n_test:]), sorted(files[:n_test])


def _instances_from_id_map(ids: np.ndarray):
    vals = [v for v in np.unique(ids) if v != 0]
    masks = np.stack([ids == v for v in vals]) if vals else np.zeros((0, *ids.shape), bool)
    return masks, vals


def load_pennfudan(root: Path = DATA_DIR / "PennFudanPed") -> SegDataset:
    """PedMasks are instance masks (0 = background, k = k-th pedestrian); every instance is a 'person'."""
    samples = {}
    for p in sorted((root / "PNGImages").glob("*.png")):
        img = np.array(Image.open(p).convert("RGB"))
        ids = np.array(Image.open(root / "PedMasks" / f"{p.stem}_mask.png"))
        masks, _ = _instances_from_id_map(ids)
        samples[p.name] = SegSample(p.name, img, (ids > 0).astype(np.int64), masks, np.ones(len(masks), np.int64))
    return _split("pennfudan", PF_CLASSES, samples)


def load_shapes(root: Path = DATA_DIR / "shapes") -> SegDataset:
    samples = {}
    for p in sorted((root / "images").glob("*.jpg")):
        img = np.array(Image.open(p).convert("RGB"))
        sem = np.array(Image.open(root / "masks" / f"{p.stem}_class.png")).astype(np.int64)
        ids = np.array(Image.open(root / "masks" / f"{p.stem}_instance.png"))
        masks, _ = _instances_from_id_map(ids)
        labels = np.array([np.bincount(sem[m], minlength=4).argmax() for m in masks], np.int64)
        samples[p.name] = SegSample(p.name, img, sem, masks, labels)
    return _split("shapes", SHAPES_CLASSES, samples)


def load_voc_masks(root: Path) -> SegDataset:
    """A dataset written by tools/convert_labelme.py: images/, masks/<name>_class.png, masks/<name>_instance.png
    and classes.txt (e.g. the author's own Blue Marker photos, annotated in LabelMe)."""
    classes = ["background"] + [c for c in (root / "classes.txt").read_text().splitlines() if c.strip()]
    samples = {}
    for p in sorted((root / "images").glob("*.jpg")):
        img = np.array(Image.open(p).convert("RGB"))
        sem = np.array(Image.open(root / "masks" / f"{p.stem}_class.png")).astype(np.int64)
        ids = np.array(Image.open(root / "masks" / f"{p.stem}_instance.png"))
        masks, _ = _instances_from_id_map(ids)
        labels = np.array([np.bincount(sem[m], minlength=len(classes)).argmax() for m in masks], np.int64)
        samples[p.name] = SegSample(p.name, img, sem, masks, labels)
    return _split(root.name, classes, samples)


def _split(name, classes, samples):
    tr, te = train_test_split_files(list(samples))
    return SegDataset(name, classes, [samples[f] for f in tr], [samples[f] for f in te])


def load_dataset(name: str) -> SegDataset:
    if name in ("shapes", "pennfudan"):
        return {"shapes": load_shapes, "pennfudan": load_pennfudan}[name]()
    return load_voc_masks(DATA_DIR / name)
