"""Task 1 (part A): test pre-trained segmentation models on the data developed in Tutorials 8/9 (Penn-Fudan).

Six torchvision semantic-segmentation models (DeepLabV3 x3, FCN x2, LR-ASPP) and the two Mask R-CNNs are run,
without any training, on all 170 Penn-Fudan images. 'person' is one of their 21 VOC / 91 COCO classes, so the
predicted person pixels are compared with the Penn-Fudan pedestrian masks.

Run:  python scripts/02_pretrained_on_pennfudan.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from seg11.data import load_dataset
from seg11.metrics import confusion, instance_scores, semantic_scores
from seg11.models import COCO_PERSON, PERSON, SEMANTIC_MODELS, load_maskrcnn, load_semantic, predict_semantic
from seg11.train import instances_to_semantic, predict_instances
from seg11.utils import METRICS_DIR, ensure_dirs, save_json

SHOW = 4  # predictions of the first SHOW test images are saved for the figure


def main():
    torch.set_num_threads(2)
    ensure_dirs()
    d = load_dataset("pennfudan")
    samples = d.train + d.test
    test_names = {s.name for s in d.test}
    print(f"Penn-Fudan: {len(samples)} images, {sum(len(s.labels) for s in samples)} pedestrians", flush=True)
    results, examples = {}, {}

    def finish(name, cms, per_image_iou, times, extra=None):
        r = {"all_170": semantic_scores(cms["all"], ["background", "person"]),
             "test_34": semantic_scores(cms["test"], ["background", "person"]),
             "sec_per_image": float(np.mean(times)), "per_image_person_IoU": per_image_iou}
        if extra:
            r.update(extra)
        results[name] = r
        a = r["all_170"]["per_class"]["person"]
        print(f"{name:30s} person IoU {a['IoU']:.3f}  Dice {a['Dice']:.3f}  P {a['precision']:.3f}  "
              f"R {a['recall']:.3f}  {r['sec_per_image']:.2f}s/img", flush=True)

    # ---- semantic models
    for name in SEMANTIC_MODELS:
        model = load_semantic(name)
        cms = {"all": np.zeros((2, 2), int), "test": np.zeros((2, 2), int)}
        per_img, times = {}, []
        for s in samples:
            t0 = time.perf_counter()
            pred, _ = predict_semantic(model, s.image)
            times.append(time.perf_counter() - t0)
            person = (pred == PERSON).astype(int)
            cm = confusion(person, s.semantic, 2)
            cms["all"] += cm
            if s.name in test_names:
                cms["test"] += cm
            per_img[s.name] = float(cm[1, 1] / max(cm[1, 1] + cm[0, 1] + cm[1, 0], 1))
        for s in d.test[:SHOW]:
            examples[f"{name}__{s.name}"] = (predict_semantic(model, s.image)[0] == PERSON)
        finish(name, cms, per_img, times, {"params": sum(q.numel() for q in model.parameters())})
        del model

    # ---- Mask R-CNN (instance segmentation), COCO 'person' only
    for version in ("v1", "v2"):
        model = load_maskrcnn(version)
        cms = {"all": np.zeros((2, 2), int), "test": np.zeros((2, 2), int)}
        per_img, times, preds, gts, preds_t, gts_t = {}, [], [], [], [], []
        for s in samples:
            t0 = time.perf_counter()
            p = predict_instances(model, s.image, keep_labels=[COCO_PERSON], relabel={COCO_PERSON: 1})
            times.append(time.perf_counter() - t0)
            g = {"masks": s.instances, "labels": s.labels}
            preds.append(p); gts.append(g)
            sem = instances_to_semantic(p, s.semantic.shape)
            cm = confusion(sem, s.semantic, 2)
            cms["all"] += cm
            if s.name in test_names:
                cms["test"] += cm; preds_t.append(p); gts_t.append(g)
            per_img[s.name] = float(cm[1, 1] / max(cm[1, 1] + cm[0, 1] + cm[1, 0], 1))
            if s.name in {x.name for x in d.test[:SHOW]}:
                examples[f"maskrcnn_{version}__{s.name}"] = sem.astype(bool)
                examples[f"maskrcnn_{version}_instances__{s.name}"] = p["masks"][p["scores"] >= 0.5]
        inst = {"all_170": instance_scores(preds, gts, [1], {1: "person"}),
                "test_34": instance_scores(preds_t, gts_t, [1], {1: "person"})}
        finish(f"maskrcnn_{version}", cms, per_img, times,
               {"params": sum(q.numel() for q in model.parameters()), "instance": inst})
        print(f"   mask AP50 {inst['all_170']['mask_AP50']:.3f}  AP75 {inst['all_170']['mask_AP75']:.3f}  "
              f"AP[.5:.95] {inst['all_170']['mask_AP50_95']:.3f}", flush=True)
        del model

    save_json(results, METRICS_DIR / "pretrained_pennfudan.json")
    np.savez_compressed(METRICS_DIR / "pretrained_pennfudan_examples.npz", **{k: v for k, v in examples.items()})


if __name__ == "__main__":
    main()
