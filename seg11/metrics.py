"""Segmentation metrics: confusion-matrix IoU / Dice / pixel accuracy, and COCO-style mask AP for instances."""
from __future__ import annotations

import numpy as np


def confusion(pred: np.ndarray, gt: np.ndarray, num_classes: int) -> np.ndarray:
    k = (gt >= 0) & (gt < num_classes)
    return np.bincount(num_classes * gt[k].astype(int) + pred[k].astype(int),
                       minlength=num_classes ** 2).reshape(num_classes, num_classes)


def semantic_scores(cm: np.ndarray, class_names) -> dict:
    """From an accumulated confusion matrix (rows = ground truth, cols = prediction)."""
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    iou = tp / np.maximum(tp + fp + fn, 1)
    dice = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    prec = tp / np.maximum(tp + fp, 1); rec = tp / np.maximum(tp + fn, 1)
    return {"pixel_accuracy": float(tp.sum() / cm.sum()), "mIoU": float(iou.mean()),
            "mIoU_foreground": float(iou[1:].mean()),
            "per_class": {n: {"IoU": float(iou[i]), "Dice": float(dice[i]), "precision": float(prec[i]),
                              "recall": float(rec[i])} for i, n in enumerate(class_names)}}


def mask_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N, H, W) bool, b: (M, H, W) bool -> (N, M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a2 = a.reshape(len(a), -1).astype(np.float32); b2 = b.reshape(len(b), -1).astype(np.float32)
    inter = a2 @ b2.T
    union = a2.sum(1)[:, None] + b2.sum(1)[None] - inter
    return inter / np.maximum(union, 1)


def _ap(recall, precision):
    mrec = np.concatenate([[0.0], recall, [1.0]]); mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def instance_ap(preds, gts, classes, thr: float) -> dict:
    """preds: per image {masks (N,H,W) bool, scores (N,), labels (N,)}; gts: per image {masks, labels}.
    All-point interpolated AP per class at mask-IoU threshold ``thr``."""
    out = {}
    for c in classes:
        recs, n_gt = [], 0
        for p, g in zip(preds, gts):
            gm = g["masks"][g["labels"] == c]; n_gt += len(gm)
            keep = p["labels"] == c
            pm, ps = p["masks"][keep], p["scores"][keep]
            order = np.argsort(-ps); pm, ps = pm[order], ps[order]
            ious = mask_iou(pm, gm); used = np.zeros(len(gm), bool)
            for i in range(len(pm)):
                j = int(np.argmax(ious[i])) if len(gm) else -1
                tp = j >= 0 and ious[i, j] >= thr and not used[j]
                if tp:
                    used[j] = True
                recs.append((float(ps[i]), tp))
        if n_gt == 0:
            continue
        recs.sort(key=lambda r: -r[0])
        tps = np.cumsum([r[1] for r in recs]); fps = np.cumsum([not r[1] for r in recs])
        rec = tps / n_gt if len(recs) else np.array([]); prec = tps / np.maximum(tps + fps, 1) if len(recs) else np.array([])
        out[c] = _ap(rec, prec)
    return out


def instance_scores(preds, gts, classes, class_names=None, score_threshold=0.5) -> dict:
    thrs = np.arange(0.5, 0.96, 0.05)
    per = {t: instance_ap(preds, gts, classes, t) for t in thrs}
    mean = {t: float(np.mean(list(v.values()))) for t, v in per.items()}
    # precision / recall at a fixed confidence and IoU 0.5
    tp = fp = n_gt = 0
    for p, g in zip(preds, gts):
        for c in classes:
            gm = g["masks"][g["labels"] == c]; n_gt += len(gm)
            keep = (p["labels"] == c) & (p["scores"] >= score_threshold)
            ious = mask_iou(p["masks"][keep][np.argsort(-p["scores"][keep])], gm); used = np.zeros(len(gm), bool)
            for i in range(len(ious)):
                j = int(np.argmax(ious[i])) if len(gm) else -1
                if j >= 0 and ious[i, j] >= 0.5 and not used[j]:
                    used[j] = True; tp += 1
                else:
                    fp += 1
    names = class_names or {c: str(c) for c in classes}
    return {"mask_AP50": mean[thrs[0]], "mask_AP75": mean[thrs[5]], "mask_AP50_95": float(np.mean(list(mean.values()))),
            "per_class_AP50": {names[c]: v for c, v in per[thrs[0]].items()},
            "precision@0.5conf": tp / max(tp + fp, 1), "recall@0.5conf": tp / max(n_gt, 1)}
