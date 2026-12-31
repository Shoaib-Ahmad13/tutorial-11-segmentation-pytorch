"""Fine-tuning loops: DeepLabV3 (semantic) and Mask R-CNN (instance) on our own classes."""
from __future__ import annotations

import random
import time

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch import nn

from seg11.data import SegSample
from seg11.models import MEAN, STD
from seg11.utils import set_seed


def _augment(img: torch.Tensor, sem: torch.Tensor, inst: torch.Tensor, rng: random.Random):
    """Horizontal flip + brightness/contrast jitter (the masks follow the flip)."""
    if rng.random() < 0.5:
        img, sem, inst = img.flip(-1), sem.flip(-1), inst.flip(-1)
    img = TF.adjust_brightness(img, rng.uniform(0.75, 1.25))
    img = TF.adjust_contrast(img, rng.uniform(0.75, 1.25))
    return img, sem, inst


# ------------------------------------------------------------------ semantic (DeepLabV3)
def _random_crop(img, sem, size, rng):
    """Random size x size crop (image and mask together); smaller sides are padded (mask pad = background)."""
    H, W = sem.shape
    ph, pw = max(0, size - H), max(0, size - W)
    if ph or pw:
        img = nn.functional.pad(img, (0, pw, 0, ph)); sem = nn.functional.pad(sem, (0, pw, 0, ph))
        H, W = sem.shape
    y, x = rng.randint(0, H - size), rng.randint(0, W - size)
    return img[:, y : y + size, x : x + size], sem[y : y + size, x : x + size]


def train_semantic(model, samples: list[SegSample], epochs=30, batch_size=8, lr=0.01, seed=42, verbose=True,
                   crop: int | None = None):
    """SGD + momentum, poly learning-rate decay (as in the DeepLab papers), cross-entropy on the main output plus
    0.5 x the auxiliary head. The weights after the last epoch are kept (no test-set model selection)."""
    set_seed(seed); rng = random.Random(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    steps = epochs * ((len(samples) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (1 - s / steps) ** 0.9)
    hist = {"loss": [], "epoch_time": []}
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter(); model.train()
        order = list(range(len(samples))); rng.shuffle(order); tot = 0.0
        for i in range(0, len(order), batch_size):
            xs, ys = [], []
            for j in order[i : i + batch_size]:
                s = samples[j]
                img, sem, _ = _augment(TF.to_tensor(s.image), torch.from_numpy(s.semantic), torch.zeros(1), rng)
                if crop:  # images of different sizes / orientations -> square crops so they can be batched
                    img, sem = _random_crop(img, sem, crop, rng)
                xs.append(TF.normalize(img, MEAN, STD)); ys.append(sem)
            x, y = torch.stack(xs), torch.stack(ys)
            out = model(x)
            loss = nn.functional.cross_entropy(out["out"], y)
            if "aux" in out:
                loss = loss + 0.5 * nn.functional.cross_entropy(out["aux"], y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(xs)
        hist["loss"].append(tot / len(samples)); hist["epoch_time"].append(time.perf_counter() - t0)
        if verbose:
            print(f"Epoch {epoch}/{epochs} - {hist['epoch_time'][-1]:.0f}s - loss {hist['loss'][-1]:.4f}", flush=True)
    return hist


@torch.no_grad()
def predict_semantic_finetuned(model, image: np.ndarray) -> np.ndarray:
    model.eval()
    x = TF.normalize(TF.to_tensor(image), MEAN, STD).unsqueeze(0)
    return model(x)["out"].argmax(1)[0].numpy()


# ------------------------------------------------------------------ instance (Mask R-CNN)
def instance_target(s: SegSample, inst: torch.Tensor | None = None) -> dict:
    masks = torch.from_numpy(s.instances) if inst is None else inst
    keep = masks.flatten(1).any(1)
    masks = masks[keep]
    boxes = []
    for m in masks:
        ys, xs = torch.where(m)
        boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    return {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.from_numpy(s.labels)[keep], "masks": masks.to(torch.uint8)}


def train_maskrcnn(model, samples: list[SegSample], epochs=8, batch_size=4, lr=0.005, seed=42, verbose=True):
    """SGD + momentum, cosine learning rate; Mask R-CNN returns its 5 losses (RPN objectness and box, detector
    class and box, mask BCE). The weights after the last epoch are kept."""
    set_seed(seed); rng = random.Random(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    steps = epochs * ((len(samples) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    hist = {"loss": [], "parts": [], "epoch_time": []}
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter(); model.train()
        order = list(range(len(samples))); rng.shuffle(order)
        tot, parts = 0.0, {}
        for i in range(0, len(order), batch_size):
            xs, tgs = [], []
            for j in order[i : i + batch_size]:
                s = samples[j]
                img, _, inst = _augment(TF.to_tensor(s.image), torch.zeros(1), torch.from_numpy(s.instances), rng)
                xs.append(img); tgs.append(instance_target(s, inst))
            losses = model(xs, tgs)
            loss = sum(losses.values())
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(xs)
            for k, v in losses.items():
                parts[k] = parts.get(k, 0.0) + v.item() * len(xs)
        hist["loss"].append(tot / len(samples))
        hist["parts"].append({k: v / len(samples) for k, v in parts.items()})
        hist["epoch_time"].append(time.perf_counter() - t0)
        if verbose:
            print(f"Epoch {epoch}/{epochs} - {hist['epoch_time'][-1]:.0f}s - loss {hist['loss'][-1]:.4f} "
                  + " ".join(f"{k.replace('loss_', '')} {v / len(samples):.3f}" for k, v in parts.items()), flush=True)
    return hist


@torch.no_grad()
def predict_instances(model, image: np.ndarray, mask_threshold=0.5, keep_labels=None, relabel=None) -> dict:
    """Mask R-CNN output as numpy: masks (N, H, W) bool, scores, labels. ``keep_labels`` filters classes (e.g. only
    COCO 'person') and ``relabel`` maps the kept labels to ours."""
    model.eval()
    o = model([TF.to_tensor(image)])[0]
    masks = (o["masks"][:, 0] >= mask_threshold).numpy()
    scores, labels = o["scores"].numpy(), o["labels"].numpy()
    if keep_labels is not None:
        k = np.isin(labels, keep_labels)
        masks, scores, labels = masks[k], scores[k], labels[k]
    if relabel is not None:
        labels = np.array([relabel[l] for l in labels], dtype=np.int64)
    return {"masks": masks, "scores": scores, "labels": labels, "boxes": o["boxes"].numpy()[
        np.isin(o["labels"].numpy(), keep_labels) if keep_labels is not None else slice(None)]}


def instances_to_semantic(pred: dict, shape, score_threshold=0.5) -> np.ndarray:
    """Paint instance masks (highest score last) into a class map, for comparison with semantic models."""
    sem = np.zeros(shape, np.int64)
    keep = pred["scores"] >= score_threshold
    for m, l, s in sorted(zip(pred["masks"][keep], pred["labels"][keep], pred["scores"][keep]), key=lambda t: t[2]):
        sem[m] = l
    return sem


@torch.no_grad()
def recalibrate_batchnorm(model, samples: list[SegSample], batch_size=8, crop: int | None = None):
    """Re-estimate BatchNorm running mean/variance with the final weights (one pass over the training images,
    cumulative average). torchvision's MobileNetV3 uses BN momentum 0.01, so the running statistics react slowly;
    for a network trained from random weights they still reflect the early, very different weights at the end
    of training, and evaluation-mode predictions collapse. Recalibrating fixes this without changing any weight.
    ``crop``: centre-crop images of mixed sizes to crop x crop so they can be batched (BatchNorm in the ASPP
    pooling branch needs more than one image per batch)."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats(); m.momentum = None  # None = cumulative moving average
    model.train()
    for i in range(0, len(samples), batch_size):
        xs = []
        for s in samples[i : i + batch_size]:
            x = TF.normalize(TF.to_tensor(s.image), MEAN, STD)
            xs.append(TF.center_crop(x, [crop, crop]) if crop else x)
        if len(xs) > 1:
            model(torch.stack(xs))
    for m, mom in zip(bns, saved):
        m.momentum = mom
    model.eval()
