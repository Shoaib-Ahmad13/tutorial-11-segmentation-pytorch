"""Figures from the saved metrics / predictions.

Run:  python scripts/05_make_figures.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from seg11.data import load_dataset
from seg11.models import LABELS
from seg11.utils import FIGURES_DIR, METRICS_DIR, load_json

INK, INK2 = "#191919", "#666666"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
SHAPE_COLORS = np.array([[0, 0, 0], [37, 125, 224], [244, 114, 48], [0, 184, 148]], np.uint8)
INSTANCE_COLORS = np.array([[37, 125, 224], [244, 114, 48], [0, 184, 148], [242, 166, 0], [238, 127, 172],
                            [0, 138, 23], [120, 90, 200], [200, 60, 60]], np.uint8)
ALL_LABELS = {**LABELS, "maskrcnn_v1": "Mask R-CNN ResNet-50-FPN", "maskrcnn_v2": "Mask R-CNN ResNet-50-FPN v2"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def overlay_instances(image, masks, alpha=0.55, colors=None):
    """Colour each instance (by its own colour, or by ``colors[i]``, e.g. its class colour)."""
    out = image.astype(float).copy()
    for i, m in enumerate(masks):
        c = INSTANCE_COLORS[i % len(INSTANCE_COLORS)] if colors is None else colors[i]
        out[m] = (1 - alpha) * out[m] + alpha * c
    return out.astype(np.uint8)


def pennfudan_figures():
    r = load_json(METRICS_DIR / "pretrained_pennfudan.json")
    names = sorted(r, key=lambda n: r[n]["all_170"]["per_class"]["person"]["IoU"])
    iou = [r[n]["all_170"]["per_class"]["person"]["IoU"] for n in names]
    t = [r[n]["sec_per_image"] for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.6, 1]}, sharey=False)
    cols = [ORANGE if n.startswith("maskrcnn") else BLUE for n in names]
    bars = axes[0].barh([ALL_LABELS[n] for n in names], iou, color=cols, edgecolor="white", linewidth=2)
    for b, v in zip(bars, iou):
        axes[0].text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9, color=INK)
    axes[0].set_xlim(0, 1); axes[0].set_xlabel("person IoU (all 170 Penn-Fudan images)")
    axes[0].set_title("Pre-trained models, no training on Penn-Fudan", loc="left", color=INK)
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
                   labels=["semantic segmentation", "instance segmentation"], frameon=False, loc="lower right")
    bars = axes[1].barh(range(len(names)), t, color=cols, edgecolor="white", linewidth=2)
    for b, v in zip(bars, t):
        axes[1].text(v + 0.05, b.get_y() + b.get_height() / 2, f"{v:.2f} s", va="center", fontsize=9, color=INK)
    axes[1].set_yticks(range(len(names)), [""] * len(names)); axes[1].set_xlim(0, max(t) * 1.2)
    axes[1].set_xlabel("CPU seconds per image (2 cores)")
    axes[1].set_title("Speed", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "pennfudan_models.png", dpi=110); plt.close(fig)

    d = load_dataset("pennfudan")
    ex = np.load(METRICS_DIR / "pretrained_pennfudan_examples.npz")
    cols_ = [("deeplabv3_resnet101", "DeepLabV3 ResNet-101"), ("lraspp_mobilenet_v3_large", "LR-ASPP MobileNetV3"),
             ("maskrcnn_v2_instances", "Mask R-CNN v2 (instances)")]
    fig, axes = plt.subplots(4, 2 + len(cols_), figsize=(4 * (2 + len(cols_)), 3.6 * 4))
    for row, s in zip(axes, d.test[:4]):
        row[0].imshow(s.image); row[0].set_title(s.name, fontsize=9)
        row[1].imshow(overlay_instances(s.image, s.instances)); row[1].set_title("ground truth (instances)", fontsize=9)
        for ax, (k, title) in zip(row[2:], cols_):
            m = ex[f"{k}__{s.name}"]
            if m.ndim == 3:
                ax.imshow(overlay_instances(s.image, m))
            else:
                ax.imshow(overlay_instances(s.image, m[None]))
                iou = load_json(METRICS_DIR / "pretrained_pennfudan.json")[k]["per_image_person_IoU"][s.name]
                title = f"{title}  (IoU {iou:.2f})"
            ax.set_title(title, fontsize=9)
        for ax in row:
            ax.axis("off")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "pennfudan_examples.jpg", dpi=70, pil_kwargs={"quality": 85})
    plt.close(fig)


def shapes_figures():
    dl = load_json(METRICS_DIR / "deeplab_shapes.json")
    mr = load_json(METRICS_DIR / "maskrcnn_shapes.json") if (METRICS_DIR / "maskrcnn_shapes.json").exists() else None
    classes = ["background", "circle", "square", "triangle"]
    series = [("DeepLabV3 MobileNetV3, fine-tuned", dl["pretrained"]["test"], BLUE),
              ("DeepLabV3 MobileNetV3, from scratch", dl["scratch"]["test"], YELLOW)]
    if mr:
        series.append(("Mask R-CNN, fine-tuned (masks merged)", mr["semantic"], ORANGE))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [1.5, 1]})
    x = np.arange(len(classes) + 1); w = 0.8 / len(series)
    for j, (lab, sc, c) in enumerate(series):
        vals = [sc["per_class"][k]["IoU"] for k in classes] + [sc["mIoU"]]
        bars = axes[0].bar(x + (j - (len(series) - 1) / 2) * w, vals, w * 0.95, color=c, label=lab,
                           edgecolor="white", linewidth=1.5)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7.5, color=INK)
    axes[0].set_xticks(x, classes + ["mean (mIoU)"]); axes[0].set_ylim(0, 1.15); axes[0].set_ylabel("test IoU")
    axes[0].legend(frameon=False, loc="upper center", ncol=3, fontsize=8.5)
    axes[0].set_title("Shapes dataset, 30 test images", loc="left", color=INK)
    for lab, h, c in (("DeepLabV3 fine-tuned", dl["pretrained"]["history"], BLUE),
                      ("DeepLabV3 from scratch", dl["scratch"]["history"], YELLOW)):
        axes[1].plot(np.arange(1, len(h["loss"]) + 1), h["loss"], color=c, lw=2, label=lab)
    if mr:
        axes[1].plot(np.arange(1, len(mr["history"]["loss"]) + 1), mr["history"]["loss"], color=ORANGE, lw=2,
                     label="Mask R-CNN (sum of 5 losses)")
    axes[1].set_yscale("log"); axes[1].set_xlabel("epoch"); axes[1].set_ylabel("training loss")
    axes[1].legend(frameon=False); axes[1].set_title("Training loss", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "shapes_results.png", dpi=110); plt.close(fig)

    d = load_dataset("shapes")
    exd = np.load(METRICS_DIR / "deeplab_shapes_examples.npz")
    exm = np.load(METRICS_DIR / "maskrcnn_shapes_examples.npz") if mr else None
    n = 4
    ncol = 5 if mr else 4
    fig, axes = plt.subplots(n, ncol, figsize=(3.2 * ncol, 3.2 * n))
    for i, row in enumerate(axes):
        s = d.test[i]
        row[0].imshow(s.image); row[0].set_title("image", fontsize=9)
        row[1].imshow(SHAPE_COLORS[s.semantic]); row[1].set_title("ground truth", fontsize=9)
        row[2].imshow(SHAPE_COLORS[exd[f"pretrained__{i}"]]); row[2].set_title("DeepLabV3 fine-tuned", fontsize=9)
        row[3].imshow(SHAPE_COLORS[exd[f"scratch__{i}"]]); row[3].set_title("DeepLabV3 from scratch", fontsize=9)
        if mr:
            masks, labels, scores = exm[f"masks__{i}"], exm[f"labels__{i}"], exm[f"scores__{i}"]
            row[4].imshow(overlay_instances(s.image, masks, alpha=0.75, colors=SHAPE_COLORS[labels]))
            for m, l, sc in zip(masks, labels, scores):
                ys, xs = np.where(m)
                if len(xs):
                    row[4].text(xs.min(), max(ys.min() - 3, 8), f"{d.class_names[l]} {sc:.2f}", fontsize=7,
                                color="white", bbox=dict(facecolor="black", alpha=0.6, pad=1, edgecolor="none"))
            row[4].set_title("Mask R-CNN (instances, class colour)", fontsize=9)
        for ax in row:
            ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=SHAPE_COLORS[k] / 255) for k in range(1, 4)]
    fig.legend(handles, ["circle", "square", "triangle"], loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(FIGURES_DIR / "shapes_examples.jpg", dpi=75, pil_kwargs={"quality": 85})
    plt.close(fig)


def own_dataset_figure(ds="blue_marker", n=5):
    from seg11.models import decode_segmentation
    r = load_json(METRICS_DIR / f"own_dataset_{ds}.json")
    ex = np.load(METRICS_DIR / f"own_dataset_{ds}_examples.npz")
    d = load_dataset(ds)
    MARK = np.array([37, 125, 224], np.uint8)
    fig, axes = plt.subplots(n, 4, figsize=(13, 3.4 * n))
    for i, (row, s) in enumerate(zip(axes, d.test[:n])):
        row[0].imshow(overlay_instances(s.image, s.instances, colors=[MARK] * len(s.instances)))
        row[0].set_title("photo + your annotation", fontsize=9)
        zs = ex[f"zeroshot__ex{i}"]
        row[1].imshow(s.image); row[1].imshow(decode_segmentation(zs), alpha=0.6)
        row[1].set_title("pre-trained DeepLabV3 (VOC classes)", fontsize=9)
        p = ex[f"deeplab__ex{i}"]
        iou = float(ex[f"deeplab_iou__ex{i}"])
        row[2].imshow(overlay_instances(s.image, (p == 1)[None], colors=[MARK]))
        row[2].set_title(f"DeepLabV3 fine-tuned (IoU {iou:.2f})", fontsize=9)
        m, sc = ex[f"maskrcnn_masks__ex{i}"], ex[f"maskrcnn_scores__ex{i}"]
        row[3].imshow(overlay_instances(s.image, m, colors=[np.array([244, 114, 48], np.uint8)] * len(m)))
        row[3].set_title("Mask R-CNN fine-tuned" + (f" (score {sc.max():.2f})" if len(sc) else " (nothing found)"),
                         fontsize=9)
        for ax in row:
            ax.axis("off")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / f"own_dataset_{ds}.jpg", dpi=70, pil_kwargs={"quality": 85})
    plt.close(fig)


if __name__ == "__main__":
    if (METRICS_DIR / "pretrained_pennfudan.json").exists():
        pennfudan_figures()
    if (METRICS_DIR / "deeplab_shapes.json").exists():
        shapes_figures()
    if (METRICS_DIR / "own_dataset_blue_marker.json").exists():
        own_dataset_figure()
