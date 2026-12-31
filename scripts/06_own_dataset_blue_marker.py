"""Task 1 + Task 2 on the author's own annotated photos ("Blue Marker", phone photos labelled in LabelMe).

1. What do the pre-trained VOC models make of a marker? (It is not one of their 21 classes.)
2. DeepLabV3-MobileNetV3 fine-tuned for background / Blue Marker (semantic segmentation).
3. Mask R-CNN ResNet-50-FPN fine-tuned for Blue Marker (instance segmentation).
Split: Tutorial 8's 80/20 split (seed 42).

Run:  python tools/convert_labelme.py --src "path/to/image data set" --out data/blue_marker
      python scripts/06_own_dataset_blue_marker.py        (~50 min on a 2-core CPU)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from seg11.data import load_dataset
from seg11.metrics import confusion, instance_scores, semantic_scores
from seg11.models import VOC_CLASSES, build_deeplab_finetune, build_maskrcnn_finetune, load_semantic, predict_semantic
from seg11.train import (instances_to_semantic, predict_instances, predict_semantic_finetuned, recalibrate_batchnorm,
                         train_maskrcnn, train_semantic)
from seg11.utils import METRICS_DIR, MODELS_DIR, ensure_dirs, save_json, set_seed

DATASET = "blue_marker"


N_EXAMPLES = 5  # test photos kept for the README figure


def main():
    torch.set_num_threads(2)
    ensure_dirs()
    data = load_dataset(DATASET)
    C = data.num_classes
    print(f"{DATASET}: classes {data.class_names}, {len(data.train)} train / {len(data.test)} test photos", flush=True)
    out, examples = {"dataset": {"classes": data.class_names,
                                 "image_sizes": sorted({str(s.image.shape[:2]) for s in data.train + data.test})}}, {}

    # 1) zero-shot: which VOC class does DeepLabV3-ResNet101 give the marker pixels?
    model = load_semantic("deeplabv3_resnet101")
    counts = np.zeros(21, np.int64)
    for i, s in enumerate(data.test):
        pred, _ = predict_semantic(model, s.image)
        counts += np.bincount(pred[s.semantic > 0], minlength=21)
        if i < N_EXAMPLES:
            examples[f"zeroshot__ex{i}"] = pred
    share = {VOC_CLASSES[i]: float(c / counts.sum()) for i, c in enumerate(counts) if c > 0}
    out["zero_shot_deeplabv3_resnet101_marker_pixels"] = dict(sorted(share.items(), key=lambda kv: -kv[1]))
    print("pre-trained DeepLabV3 labels the marker pixels as:", {k: f"{v:.1%}" for k, v in share.items()}, flush=True)
    del model

    # 2) DeepLabV3-MobileNetV3 fine-tuned (480 x 480 random crops for training, full photos for testing)
    set_seed(42)
    model = build_deeplab_finetune(C, "mobilenet_v3_large")
    t0 = time.perf_counter()
    hist = train_semantic(model, data.train, epochs=40, crop=480)
    train_min = (time.perf_counter() - t0) / 60
    torch.save(model.state_dict(), MODELS_DIR / f"deeplabv3_mobilenet_{DATASET}_raw.pt")
    recalibrate_batchnorm(model, data.train, crop=480)
    cm = np.zeros((C, C), int)
    for i, s in enumerate(data.test):
        p = predict_semantic_finetuned(model, s.image)
        c = confusion(p, s.semantic, C); cm += c
        if i < N_EXAMPLES:  # only the photos shown in the README figure, under neutral keys (no file names)
            examples[f"deeplab__ex{i}"] = p
            examples[f"deeplab_iou__ex{i}"] = np.float32(c[1, 1] / max(c[1, 1] + c[0, 1] + c[1, 0], 1))
    sem = semantic_scores(cm, data.class_names)
    out["deeplabv3_mobilenet"] = {"history": hist, "train_minutes": train_min, "test": sem,
                                  "epochs": 40, "crop": 480}
    print("DeepLabV3:", {k: round(v["IoU"], 3) for k, v in sem["per_class"].items()}, f"mIoU {sem['mIoU']:.3f}",
          flush=True)
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()},
               MODELS_DIR / f"deeplabv3_mobilenet_{DATASET}.pt")
    del model

    # 3) Mask R-CNN fine-tuned
    set_seed(42)
    model = build_maskrcnn_finetune(C, "v1", min_size=480, max_size=640)
    t0 = time.perf_counter()
    mh = train_maskrcnn(model, data.train, epochs=8, batch_size=2)
    mtrain_min = (time.perf_counter() - t0) / 60
    preds, gts, cm = [], [], np.zeros((C, C), int)
    for i, s in enumerate(data.test):
        p = predict_instances(model, s.image)
        preds.append(p); gts.append({"masks": s.instances, "labels": s.labels})
        cm += confusion(instances_to_semantic(p, s.semantic.shape), s.semantic, C)
        k = p["scores"] >= 0.5
        if i < N_EXAMPLES:
            examples[f"maskrcnn_masks__ex{i}"] = p["masks"][k]; examples[f"maskrcnn_scores__ex{i}"] = p["scores"][k]
    inst = instance_scores(preds, gts, list(range(1, C)), dict(enumerate(data.class_names)))
    msem = semantic_scores(cm, data.class_names)
    out["maskrcnn"] = {"history": mh, "train_minutes": mtrain_min, "instance": inst, "semantic": msem, "epochs": 8}
    print("Mask R-CNN:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in inst.items()},
          f"| as semantic mIoU {msem['mIoU']:.3f}", flush=True)
    save_json(out, METRICS_DIR / f"own_dataset_{DATASET}.json")
    np.savez_compressed(METRICS_DIR / f"own_dataset_{DATASET}_examples.npz", **examples)


if __name__ == "__main__":
    main()
