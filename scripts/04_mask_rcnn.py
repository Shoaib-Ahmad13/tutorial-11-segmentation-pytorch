"""Task 2: Mask R-CNN.

Mask R-CNN = Faster R-CNN (backbone + FPN, region proposal network, RoI head for class + box) + a mask head:
RoIAlign (14x14) -> 4 conv layers -> transposed conv -> one 28x28 mask per class for every detected object.

* zero-shot on Penn-Fudan (COCO 'person') - evaluated in scripts/02_pretrained_on_pennfudan.py
* fine-tuned here on the shapes dataset: COCO-pretrained Mask R-CNN ResNet-50-FPN with new box and mask predictors
  for circle / square / triangle, trained for 8 epochs at 320 px.

Run:  python scripts/04_mask_rcnn.py      (~40 min on a 2-core CPU)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from seg11.data import load_dataset
from seg11.metrics import confusion, instance_scores, semantic_scores
from seg11.models import build_maskrcnn_finetune
from seg11.train import instances_to_semantic, predict_instances, train_maskrcnn
from seg11.utils import METRICS_DIR, MODELS_DIR, ensure_dirs, save_json, set_seed

EPOCHS = 8


def main():
    torch.set_num_threads(2)
    ensure_dirs()
    data = load_dataset("shapes")
    set_seed(42)
    model = build_maskrcnn_finetune(num_classes=4, version="v1", min_size=320, max_size=320)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Mask R-CNN ResNet-50-FPN for 3 classes + background: {n_params:,} parameters", flush=True)
    print(model.roi_heads.mask_head, model.roi_heads.mask_predictor, sep="\n", flush=True)
    hist = train_maskrcnn(model, data.train, epochs=EPOCHS)

    preds, gts, cm, times = [], [], np.zeros((4, 4), int), []
    for s in data.test:
        t0 = time.perf_counter()
        p = predict_instances(model, s.image); times.append(time.perf_counter() - t0)
        preds.append(p); gts.append({"masks": s.instances, "labels": s.labels})
        cm += confusion(instances_to_semantic(p, s.semantic.shape), s.semantic, 4)
    names = {i: n for i, n in enumerate(data.class_names)}
    inst = instance_scores(preds, gts, [1, 2, 3], names)
    sem = semantic_scores(cm, data.class_names)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in inst.items()}, flush=True)
    print("as semantic segmentation:", {c: round(v["IoU"], 3) for c, v in sem["per_class"].items()},
          f"mIoU {sem['mIoU']:.4f}", flush=True)
    torch.save(model.state_dict(), MODELS_DIR / "maskrcnn_shapes.pt")
    save_json({"params": n_params, "epochs": EPOCHS, "history": hist, "instance": inst, "semantic": sem,
               "sec_per_image": float(np.mean(times))}, METRICS_DIR / "maskrcnn_shapes.json")
    ex = {}
    for i, p in enumerate(preds[:6]):
        k = p["scores"] >= 0.5
        ex[f"masks__{i}"] = p["masks"][k]; ex[f"labels__{i}"] = p["labels"][k]; ex[f"scores__{i}"] = p["scores"][k]
    np.savez_compressed(METRICS_DIR / "maskrcnn_shapes_examples.npz", **ex)


if __name__ == "__main__":
    main()
