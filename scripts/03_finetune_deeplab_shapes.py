"""Task 1 (part B): train DeepLabV3 on our own classes - the synthetic shapes dataset of Tutorials 8/9, now with
pixel masks (circle / square / triangle / background).

The pre-trained models only know the 21 VOC classes, so they cannot segment 'circle' or 'triangle'. DeepLabV3 with
a MobileNetV3 backbone is fine-tuned from its COCO/VOC weights (new last layer for 4 classes) and, for comparison,
the same network is trained from random weights.

Run:  python scripts/03_finetune_deeplab_shapes.py      (~25 min on a 2-core CPU)
      python scripts/03_finetune_deeplab_shapes.py --eval-only   (re-evaluate the saved weights)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn
from torchvision.models import segmentation as S

from seg11.data import load_dataset
from seg11.metrics import confusion, semantic_scores
from seg11.models import build_deeplab_finetune
from seg11.train import predict_semantic_finetuned, recalibrate_batchnorm, train_semantic
from seg11.utils import load_json
from seg11.utils import METRICS_DIR, MODELS_DIR, ensure_dirs, save_json, set_seed

EPOCHS = 30


def evaluate(model, data):
    cm = np.zeros((4, 4), int); preds = []
    for s in data.test:
        p = predict_semantic_finetuned(model, s.image); preds.append(p)
        cm += confusion(p, s.semantic, 4)
    return semantic_scores(cm, data.class_names), cm, preds


def main():
    torch.set_num_threads(2)
    ensure_dirs()
    data = load_dataset("shapes")
    print(f"shapes: {len(data.train)} train / {len(data.test)} test images", flush=True)
    out, examples = {}, {}
    for variant in ("pretrained", "scratch"):
        set_seed(42)
        if variant == "pretrained":
            model = build_deeplab_finetune(4, "mobilenet_v3_large")
        else:
            model = S.deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=4, aux_loss=True)
        print(f"\n=== DeepLabV3-MobileNetV3, {variant}: {sum(p.numel() for p in model.parameters()):,} params",
              flush=True)
        ck = MODELS_DIR / f"deeplabv3_mobilenet_shapes_{variant}_raw.pt"
        if "--eval-only" in sys.argv and ck.exists():  # re-evaluate saved weights (training is deterministic)
            model.load_state_dict(torch.load(ck)); hist = load_json(METRICS_DIR / "deeplab_shapes.json")[variant]["history"]
        else:
            hist = train_semantic(model, data.train, epochs=EPOCHS)
            torch.save(model.state_dict(), ck)
        before, _, _ = evaluate(model, data)               # BN running statistics as left by training
        recalibrate_batchnorm(model, data.train)           # re-estimate them with the final weights
        scores, cm, preds = evaluate(model, data)
        print("before BN recalibration mIoU", round(before["mIoU"], 4), "| after:",
              {k: round(v, 4) for k, v in scores.items() if k != "per_class"},
              {c: round(v["IoU"], 3) for c, v in scores["per_class"].items()}, flush=True)
        out[variant] = {"history": hist, "test": scores, "test_before_bn_recalibration": before,
                        "confusion": cm.tolist(), "params": sum(p.numel() for p in model.parameters()),
                        "epochs": EPOCHS}
        examples.update({f"{variant}__{i}": p for i, p in enumerate(preds[:6])})
        # final weights in half precision (22 MB, small enough for GitHub); load with .float()
        torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()},
                   MODELS_DIR / f"deeplabv3_mobilenet_shapes_{variant}.pt")
    save_json(out, METRICS_DIR / "deeplab_shapes.json")
    np.savez_compressed(METRICS_DIR / "deeplab_shapes_examples.npz", **examples)


if __name__ == "__main__":
    main()
