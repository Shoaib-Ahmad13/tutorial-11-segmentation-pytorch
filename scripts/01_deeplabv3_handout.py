"""The handout: DeepLabV3 (ResNet-101 backbone, pretrained) on an image, decoded with the Pascal VOC palette.

Run:  python scripts/01_deeplabv3_handout.py                      # three Penn-Fudan street images
      python scripts/01_deeplabv3_handout.py --image my_photo.jpg  # your own image
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch
from PIL import Image

from seg11.models import VOC_CLASSES, VOC_COLORS, decode_segmentation, load_semantic, predict_semantic, preprocess
from seg11.utils import DATA_DIR, FIGURES_DIR, METRICS_DIR, ensure_dirs, save_json

DEMO_IMAGES = ["FudanPed00001.png", "PennPed00011.png", "PennPed00066.png"]


def architecture_shapes(model, image):
    """Tensor shapes through DeepLabV3 (forward hooks)."""
    shapes = {}
    hooks = [model.backbone.register_forward_hook(lambda m, i, o: shapes.update(
        {f"backbone '{k}'": tuple(v.shape) for k, v in o.items()}))]
    aspp = model.classifier[0]
    names = ["ASPP 1x1 conv", "ASPP 3x3 conv, rate 12", "ASPP 3x3 conv, rate 24", "ASPP 3x3 conv, rate 36",
             "ASPP image pooling"]
    for n, branch in zip(names, aspp.convs):
        hooks.append(branch.register_forward_hook(lambda m, i, o, n=n: shapes.update({n: tuple(o.shape)})))
    hooks.append(aspp.project.register_forward_hook(lambda m, i, o: shapes.update({"ASPP concat + 1x1 projection": tuple(o.shape)})))
    hooks.append(model.classifier.register_forward_hook(lambda m, i, o: shapes.update({"classifier (21 classes)": tuple(o.shape)})))
    x = preprocess(image)
    with torch.no_grad():
        out = model(x)
    for h in hooks:
        h.remove()
    shapes = {"input": tuple(x.shape), **shapes, "upsampled output 'out'": tuple(out["out"].shape)}
    return shapes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", nargs="*", default=None)
    a = p.parse_args()
    torch.set_num_threads(2)
    ensure_dirs()
    paths = a.image or [str(DATA_DIR / "PennFudanPed" / "PNGImages" / n) for n in DEMO_IMAGES]

    model = load_semantic("deeplabv3_resnet101")  # handout: models.segmentation.deeplabv3_resnet101(pretrained=True)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"DeepLabV3-ResNet101: {n_params:,} parameters")

    first = np.array(Image.open(paths[0]).convert("RGB"))
    shapes = architecture_shapes(model, first)
    for k, v in shapes.items():
        print(f"  {k:32s} {v}")

    results = []
    fig, axes = plt.subplots(len(paths), 4, figsize=(17, 4.2 * len(paths)), squeeze=False)
    for row, path in zip(axes, paths):
        image = np.array(Image.open(path).convert("RGB"))
        t0 = time.perf_counter()
        pred, prob = predict_semantic(model, image)
        dt = time.perf_counter() - t0
        seg = decode_segmentation(pred)
        present = [int(c) for c in np.unique(pred)]
        share = {VOC_CLASSES[c]: float((pred == c).mean()) for c in present}
        results.append({"image": Path(path).name, "size": list(image.shape[:2]), "seconds": dt, "classes": share,
                        "mean_confidence": float(prob.max(0).mean())})
        print(Path(path).name, {k: f"{v:.1%}" for k, v in share.items()}, f"{dt:.2f}s")
        row[0].imshow(image); row[0].set_title("Original Image")
        row[1].imshow(seg); row[1].set_title("Segmentation (handout palette)")
        row[2].imshow(image); row[2].imshow(seg, alpha=0.55); row[2].set_title("Overlay")
        im = row[3].imshow(prob.max(0), cmap="magma", vmin=0, vmax=1); row[3].set_title("Confidence (max softmax)")
        fig.colorbar(im, ax=row[3], fraction=0.046)
        row[1].legend(handles=[Patch(color=VOC_COLORS[c] / 255, label=VOC_CLASSES[c]) for c in present],
                      loc="lower right", fontsize=8, framealpha=0.9)
        for ax in row:
            ax.axis("off")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "deeplabv3_handout.jpg", dpi=80, pil_kwargs={"quality": 88})
    plt.close(fig)
    save_json({"model": "deeplabv3_resnet101", "weights": "COCO_WITH_VOC_LABELS_V1", "params": n_params,
               "architecture_shapes": {k: list(v) for k, v in shapes.items()}, "images": results},
              METRICS_DIR / "deeplabv3_handout.json")


if __name__ == "__main__":
    main()
