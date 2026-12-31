"""Builds notebooks/tutorial11_segmentation.ipynb (then executed with nbconvert)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Tutorial 11 — Semantic Segmentation with a Pre-Trained DeepLabV3 (PyTorch)

The handout loads `deeplabv3_resnet101` from torchvision, segments an image and colours the result with the
Pascal VOC palette. This notebook runs the handout, explains the DeepLabV3 architecture, and answers the tasks:

* **Task 1** — test models on the data developed in the earlier tutorials (Penn-Fudan pedestrians and the synthetic
  shapes dataset, now with pixel masks).
* **Task 2** — implement Mask R-CNN.

Heavy runs are done by `scripts/`; this notebook runs the handout live and loads the saved results.""")
code("""%config InlineBackend.figure_format = "jpeg"
import sys, os
sys.path.insert(0, os.path.abspath(".."))
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from PIL import Image
from IPython.display import Image as Show, display
from seg11.utils import FIGURES_DIR, METRICS_DIR, DATA_DIR, load_json
from seg11.models import LABELS
torch.set_num_threads(2)
plt.rcParams["figure.dpi"] = 80""")

md("""## 1. Semantic segmentation and DeepLabV3

**Semantic segmentation** gives every pixel a class label (here one of 21 Pascal VOC classes). Unlike object
detection there are no boxes, and unlike *instance* segmentation two people next to each other get the same label.

**DeepLabV3** (Chen et al., 2017):
1. **Backbone with atrous (dilated) convolutions** — a ResNet-101 whose last two stages use dilation instead of
   stride, so the feature map is 1/8 of the input instead of 1/32 (more spatial detail).
2. **ASPP (Atrous Spatial Pyramid Pooling)** — five parallel branches look at the same features at different
   scales: a 1×1 conv, three 3×3 convs with dilation rates 12, 24 and 36, and global image pooling. Their outputs are
   concatenated and projected to 256 channels.
3. **Classifier** — 3×3 conv + 1×1 conv to 21 class scores, then bilinear upsampling to the input size.

(The handout's title says DeepLabV3**+**, which adds a decoder that merges low-level features; torchvision provides
DeepLabV3, which is what the handout's code loads.)""")
code("""from seg11.models import load_semantic, predict_semantic, decode_segmentation, VOC_CLASSES
model = load_semantic("deeplabv3_resnet101")   # handout: models.segmentation.deeplabv3_resnet101(pretrained=True)
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")
for k, v in load_json(METRICS_DIR / "deeplabv3_handout.json")["architecture_shapes"].items():
    print(f"  {k:32s} {tuple(v)}")""")

md("## 2. The handout: segment an image")
code("""image = np.array(Image.open(DATA_DIR / "PennFudanPed" / "PNGImages" / "PennPed00066.png").convert("RGB"))
output_predictions, prob = predict_semantic(model, image)       # argmax over the 21 class scores
segmentation_map = decode_segmentation(output_predictions)     # the handout's colour function
print({VOC_CLASSES[c]: f"{(output_predictions == c).mean():.1%}" for c in np.unique(output_predictions)})
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1); plt.title("Original Image"); plt.imshow(image); plt.axis("off")
plt.subplot(1, 2, 2); plt.title("Segmentation"); plt.imshow(segmentation_map); plt.axis("off")
plt.show()""")
code("display(Show(str(FIGURES_DIR / 'deeplabv3_handout.jpg'), width=900))")

md("""## 3. Task 1 (A) — pre-trained models on Penn-Fudan

Penn-Fudan (used in Tutorials 8 and 9) has a pixel mask for every labelled pedestrian. All six torchvision semantic
models and two Mask R-CNNs are run without any training on all 170 images and their 'person' pixels are compared
with the masks.""")
code("""r = load_json(METRICS_DIR / "pretrained_pennfudan.json")
names = {**LABELS, "maskrcnn_v1": "Mask R-CNN ResNet-50-FPN", "maskrcnn_v2": "Mask R-CNN ResNet-50-FPN v2"}
rows = []
for k, v in r.items():
    p = v["all_170"]["per_class"]["person"]
    rows.append({"model": names[k], "params (M)": round(v["params"] / 1e6, 1), "person IoU": p["IoU"], "Dice": p["Dice"],
                 "precision": p["precision"], "recall": p["recall"], "pixel acc.": v["all_170"]["pixel_accuracy"],
                 "s / image": v["sec_per_image"]})
pd.DataFrame(rows).sort_values("person IoU", ascending=False).round(3).reset_index(drop=True)""")
code("display(Show(str(FIGURES_DIR / 'pennfudan_models.png'), width=950))")
code("display(Show(str(FIGURES_DIR / 'pennfudan_examples.jpg'), width=950))")

md("""## 4. Task 1 (B) — training DeepLabV3 on our own classes (shapes)

The pre-trained models only know the VOC classes. The shapes dataset (Tutorials 8/9) was regenerated with the same
seed, now with pixel masks, and DeepLabV3-MobileNetV3 was fine-tuned for circle / square / triangle (and, for
comparison, trained from random weights).""")
code("""dl = load_json(METRICS_DIR / "deeplab_shapes.json")
pd.DataFrame({v: {**{c: s["test"]["per_class"][c]["IoU"] for c in ["background", "circle", "square", "triangle"]},
                  "mIoU": s["test"]["mIoU"], "pixel acc.": s["test"]["pixel_accuracy"],
                  "train min": sum(s["history"]["epoch_time"]) / 60} for v, s in dl.items()}).T.round(3)""")

md("""## 5. Task 2 — Mask R-CNN

**Mask R-CNN** (He et al., 2017) extends Faster R-CNN (Tutorial 8) with a third branch:

1. **Backbone + FPN** — ResNet-50 with a Feature Pyramid Network gives features at several scales.
2. **Region Proposal Network** — proposes boxes that may contain an object.
3. **RoIAlign** — crops a fixed-size feature map for every proposal with bilinear sampling (no rounding, unlike
   RoIPool), which matters for pixel-accurate masks.
4. **Box head** — class scores and box refinement (as in Faster R-CNN).
5. **Mask head** — 4 conv layers + a transposed conv predict a 28×28 mask *for each class*; the mask of the
   predicted class is resized into the box.

Loss = RPN objectness + RPN box + classification + box regression + per-pixel binary cross-entropy of the mask.

### 5.1 Pre-trained Mask R-CNN on Penn-Fudan (instances)""")
code("""rows = []
for k in ("maskrcnn_v1", "maskrcnn_v2"):
    for split in ("all_170", "test_34"):
        i = r[k]["instance"][split]
        rows.append({"model": names[k], "images": split, "mask AP@0.5": i["mask_AP50"], "mask AP@0.75": i["mask_AP75"],
                     "mask AP@[.5:.95]": i["mask_AP50_95"], "precision": i["precision@0.5conf"], "recall": i["recall@0.5conf"]})
pd.DataFrame(rows).round(3)""")
md("### 5.2 Mask R-CNN fine-tuned on the shapes dataset")
code("""mr = load_json(METRICS_DIR / "maskrcnn_shapes.json")
i = mr["instance"]
print({k: round(v, 3) for k, v in i.items() if isinstance(v, float)})
print("per-class mask AP@0.5:", {k: round(v, 3) for k, v in i["per_class_AP50"].items()})
print("merged into a semantic map: mIoU", round(mr["semantic"]["mIoU"], 3))""")
code("display(Show(str(FIGURES_DIR / 'shapes_results.png'), width=950))")
code("display(Show(str(FIGURES_DIR / 'shapes_examples.jpg'), width=950))")
md("""## 6. Both tasks on my own annotated photos (Blue Marker)

Phone photos of a blue marker, annotated in LabelMe (polygons / rectangles) and converted with
`tools/convert_labelme.py` (Tutorial 8's 80 / 20 split).

![samples](../results/figures/blue_marker_samples.jpg)""")
code("""own = load_json(METRICS_DIR / "own_dataset_blue_marker.json")
print("pre-trained DeepLabV3 labels the marker pixels as:",
      {k: f"{v:.1%}" for k, v in own["zero_shot_deeplabv3_resnet101_marker_pixels"].items()})
dl, mr = own["deeplabv3_mobilenet"], own["maskrcnn"]
pd.DataFrame({
    "DeepLabV3 MobileNetV3 (fine-tuned)": {**{k: dl["test"]["per_class"]["Blue Marker"][k] for k in ("IoU", "Dice", "precision", "recall")},
                                           "mask AP@0.5": None, "mask AP@[.5:.95]": None, "train min": dl["train_minutes"]},
    "Mask R-CNN (fine-tuned)": {**{k: mr["semantic"]["per_class"]["Blue Marker"][k] for k in ("IoU", "Dice", "precision", "recall")},
                                "mask AP@0.5": mr["instance"]["mask_AP50"], "mask AP@[.5:.95]": mr["instance"]["mask_AP50_95"],
                                "train min": mr["train_minutes"]}}).T.astype(float).round(3)""")
code("display(Show(str(FIGURES_DIR / 'own_dataset_blue_marker.jpg'), width=850))")
md("## 7. Conclusions\n\nSee the README for the discussion.")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
Path("notebooks").mkdir(exist_ok=True)
nbf.write(nb, "notebooks/tutorial11_segmentation.ipynb")
print("written")
