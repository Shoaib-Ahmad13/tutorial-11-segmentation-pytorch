<div align="center">

# Semantic & Instance Segmentation in PyTorch

**Tutorial 11 · RAI-833 Deep Learning**

DeepLabV3 · Pre-trained model comparison · Fine-tuning on custom classes · Mask R-CNN

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![torchvision](https://img.shields.io/badge/torchvision-segmentation%20%7C%20detection-EE4C2C)
![Tests](https://img.shields.io/badge/tests-6%20passing-2ea44f)
![CPU](https://img.shields.io/badge/runs%20on-CPU-555555)

<img src="results/figures/deeplabv3_handout.jpg" width="900" alt="DeepLabV3 segmentation results">

</div>

---

## Overview

The handout segments an image with a pre-trained **DeepLabV3 (ResNet-101)** from torchvision and colours the result
with the Pascal VOC palette. This repository reproduces the handout, explains the architecture, and completes both
tasks on the data developed in Tutorials 8 and 9:

| Part | Description | Code |
|---|---|---|
| **Handout** | DeepLabV3-ResNet101 on street images, VOC colour decoding, overlay and confidence maps | [`scripts/01_deeplabv3_handout.py`](scripts/01_deeplabv3_handout.py) |
| **Task 1 (A)** | 8 pre-trained models tested on **Penn-Fudan** (170 images with pedestrian masks) | [`scripts/02_pretrained_on_pennfudan.py`](scripts/02_pretrained_on_pennfudan.py) |
| **Task 1 (B)** | DeepLabV3 trained on our own classes: the **shapes** dataset, regenerated with pixel masks | [`scripts/03_finetune_deeplab_shapes.py`](scripts/03_finetune_deeplab_shapes.py) |
| **Task 2** | **Mask R-CNN**: architecture, zero-shot on Penn-Fudan, fine-tuned on shapes | [`scripts/04_mask_rcnn.py`](scripts/04_mask_rcnn.py) |
| **Both tasks on my own data** | Photos of a **Blue Marker** that I took and annotated in LabelMe: DeepLabV3 and Mask R-CNN fine-tuned and tested | [`scripts/06_own_dataset_blue_marker.py`](scripts/06_own_dataset_blue_marker.py) |

A fully executed walkthrough is in [`notebooks/tutorial11_segmentation.ipynb`](notebooks/tutorial11_segmentation.ipynb).

## Key results

<table>
<tr><th>Penn-Fudan pedestrians (no training)</th><th>Shapes dataset (trained on 120 images)</th></tr>
<tr><td>

| Model | Person IoU | s / image |
|---|---:|---:|
| Mask R-CNN ResNet-50-FPN v2 | **0.795** | 2.88 |
| DeepLabV3 ResNet-50 | 0.792 | 1.98 |
| DeepLabV3 ResNet-101 *(handout)* | 0.791 | 3.87 |
| LR-ASPP MobileNetV3 | 0.737 | **0.15** |

</td><td>

| Model | Test mIoU | Mask AP@[.5:.95] |
|---|---:|---:|
| DeepLabV3 MobileNetV3, from scratch | 0.826 | – |
| DeepLabV3 MobileNetV3, fine-tuned | 0.912 | – |
| **Mask R-CNN, fine-tuned** | **0.972** | **0.970** |

</td></tr>
</table>

* **On Penn-Fudan, all ResNet-based models are within 0.006 IoU of each other.** The handout's DeepLabV3-ResNet-101
  is no more accurate than ResNet-50 models that run twice as fast.
* **The main source of "error" on Penn-Fudan is the dataset, not the models.** Penn-Fudan does not label every
  person in an image. The models segment those people correctly, and each such pixel counts as a false positive.
* **Pre-trained weights matter for our own classes.** Fine-tuning DeepLabV3 from its COCO weights gives mIoU 0.912,
  against 0.826 from random weights.
* **On my own photos (Blue Marker), both models learn the new object.** DeepLabV3 reaches
  marker IoU 0.78 and Mask R-CNN 0.80, with mask AP@0.5 = 0.99. The pre-trained models had labelled 93 % of the
  marker pixels as background.
* **Mask R-CNN is the most accurate model on shapes.** It reaches mask AP@0.5 = 1.00 and mIoU 0.972, because each
  object's mask is predicted inside a tight box.

---

## Table of contents

1. [Semantic segmentation and DeepLabV3](#1-semantic-segmentation-and-deeplabv3)
2. [The handout](#2-the-handout)
3. [Data from Tutorials 8 and 9](#3-data-from-tutorials-8-and-9)
4. [Task 1 (A): pre-trained models on Penn-Fudan](#4-task-1-a-pre-trained-models-on-penn-fudan)
5. [Task 1 (B): DeepLabV3 on our own classes](#5-task-1-b-deeplabv3-on-our-own-classes)
6. [Task 2: Mask R-CNN](#6-task-2-mask-r-cnn)
7. [Both tasks on my own annotated photos](#7-both-tasks-on-my-own-annotated-photos)
8. [Getting started](#8-getting-started)
9. [Project structure](#9-project-structure)
10. [Notes on the handout and limitations](#10-notes-on-the-handout-and-limitations)
11. [References](#11-references)

---

## 1. Semantic segmentation and DeepLabV3

**Semantic segmentation** assigns a class to **every pixel**. Unlike object detection there are no boxes. Unlike
*instance* segmentation (section 6), two people standing side by side receive the same label.

**DeepLabV3** (Chen et al., 2017) has three parts:

```mermaid
flowchart LR
    A["Image<br/>3 × 520 × 542"] --> B["ResNet-101<br/>atrous conv in stages 4–5<br/>output stride 8"]
    B --> C1["1×1 conv"]
    B --> C2["3×3 conv, rate 12"]
    B --> C3["3×3 conv, rate 24"]
    B --> C4["3×3 conv, rate 36"]
    B --> C5["global image pooling"]
    C1 & C2 & C3 & C4 & C5 --> D["concat + 1×1 conv<br/>256 channels"]
    D --> E["3×3 conv → 1×1 conv<br/>21 class scores"]
    E --> F["bilinear upsampling<br/>21 × 520 × 542"]
```

1. **Atrous (dilated) backbone.** The last two ResNet stages use dilation instead of stride. The feature map stays
   at 1/8 of the input (65 × 68 instead of 17 × 17) without losing receptive field.
2. **ASPP (Atrous Spatial Pyramid Pooling).** Five parallel branches see the same features at different scales
   (dilation rates 12, 24 and 36, plus global context), so the network can recognise both small and large objects.
3. **Classifier and upsampling.** The network predicts 21 class scores at 1/8 resolution, then bilinearly
   upsamples them to the input size.

These tensor shapes were measured with forward hooks on the real model (`results/metrics/deeplabv3_handout.json`):

| Stage | Output shape |
|---|---|
| input | 1 × 3 × 520 × 542 |
| backbone `out` (ResNet stage 5) | 1 × 2048 × 65 × 68 |
| each ASPP branch | 1 × 256 × 65 × 68 |
| ASPP concat + projection | 1 × 256 × 65 × 68 |
| classifier | 1 × 21 × 65 × 68 |
| upsampled output | 1 × 21 × 520 × 542 |

---

## 2. The handout

| Step | Handout | This repository |
|---|---|---|
| Load model | `deeplabv3_resnet101(pretrained=True)` | `deeplabv3_resnet101(weights=COCO_WITH_VOC_LABELS_V1)`, which replaces the deprecated `pretrained=True`. 61.0 M parameters |
| Preprocess | `ToTensor` + ImageNet `Normalize` | Same, plus resizing the short side to 520 px, as the weights were trained |
| Inference | `model(x)['out'][0].argmax(0)` | Same, with the output upsampled to the original image size |
| Visualise | `decode_segmentation` with the 21-colour VOC palette | The handout's function unchanged, plus an overlay and a confidence map |

The figure at the top of this page shows three Penn-Fudan street images. The model separates people from the
background with high confidence: the mean maximum softmax is 0.94–0.99. It also finds a **bicycle** in the third
image. The confidence map (right column) is lowest along object boundaries, where it is genuinely ambiguous which
class a pixel belongs to.

Use your own image:

```bash
python scripts/01_deeplabv3_handout.py --image path/to/photo.jpg
```

---

## 3. Data from Tutorials 8 and 9

| Dataset | Images | Objects | Masks | Split |
|---|---:|---:|---|---|
| **Penn-Fudan pedestrians** | 170 | 423 people | instance masks (PedMasks) | Tutorial 8's split, 136 / 34 |
| **Synthetic shapes** (circle, square, triangle) | 150 | 373 shapes | class + instance masks | Tutorial 8's split, 120 / 30 |
| **My own photos: Blue Marker** (section 7) | my own photos | one marker per photo | LabelMe polygons → class + instance masks | Tutorial 8's 80 / 20 split |

The shapes dataset was created in Tutorial 8 with boxes only. [`tools/make_synthetic_dataset.py`](tools/make_synthetic_dataset.py)
now also draws every shape into a class mask and an instance mask. It uses the same generator and seed, and I
checked that all 150 images and annotation files are **byte-for-byte identical** to the Tutorial 8/9 data.

---

## 4. Task 1 (A): pre-trained models on Penn-Fudan

Eight torchvision models are run **without any training** on all 170 images. Their predicted *person* pixels are
compared with the pedestrian masks.

<p align="center"><img src="results/figures/pennfudan_models.png" width="950" alt="Model comparison on Penn-Fudan"></p>

| Model | Params | Person IoU | Dice | Precision | Recall | CPU s / image |
|---|---:|---:|---:|---:|---:|---:|
| Mask R-CNN ResNet-50-FPN v2 | 46.4 M | **0.795** | **0.886** | 0.820 | **0.963** | 2.88 |
| FCN ResNet-50 | 35.3 M | 0.792 | 0.884 | **0.824** | 0.953 | 1.79 |
| DeepLabV3 ResNet-50 | 42.0 M | 0.792 | 0.884 | 0.821 | 0.957 | 1.98 |
| Mask R-CNN ResNet-50-FPN | 44.4 M | 0.791 | 0.883 | 0.822 | 0.954 | 2.28 |
| **DeepLabV3 ResNet-101** *(handout)* | 61.0 M | 0.791 | 0.883 | 0.818 | 0.959 | 3.87 |
| FCN ResNet-101 | 54.3 M | 0.789 | 0.882 | 0.820 | 0.953 | 2.74 |
| LR-ASPP MobileNetV3 | 3.2 M | 0.737 | 0.849 | 0.802 | 0.901 | **0.15** |
| DeepLabV3 MobileNetV3 | 11.0 M | 0.731 | 0.845 | 0.789 | 0.909 | 0.25 |

<p align="center"><img src="results/figures/pennfudan_examples.jpg" width="950" alt="Example predictions on Penn-Fudan"></p>

**Findings:**

* **Recall is very high (0.95–0.96) but precision is only about 0.82.** The examples show why. In rows 2 and 3,
  Penn-Fudan labels only the front pedestrian, while every model correctly segments the second person behind. Those
  correct pixels count as false positives. Much of the remaining "error" is therefore incomplete ground truth, not
  model mistakes.
* **Bigger is not better here.** All six ResNet-based models land between 0.789 and 0.795 IoU. The handout's
  ResNet-101 is the slowest model but not the most accurate. DeepLabV3 ResNet-50 and FCN ResNet-50 match it at
  about half the cost.
* **Mobile models trade about 0.06 IoU for 7–25× faster inference.** LR-ASPP (3.2 M parameters, 0.15 s per image)
  is the practical choice for real-time use on a CPU.

---

## 5. Task 1 (B): DeepLabV3 on our own classes

The pre-trained models only know the 21 VOC classes, so they cannot segment a circle or a triangle. I therefore
trained **DeepLabV3-MobileNetV3** on the shapes dataset in two ways:

* **fine-tuned:** COCO/VOC weights, with the last layer of the main and auxiliary heads replaced for 4 classes;
* **from scratch:** random weights.

Both use 30 epochs, SGD with momentum and a poly learning rate, cross-entropy plus 0.5 × the auxiliary loss,
flip and colour augmentation, and about 10 minutes on a CPU.

<p align="center"><img src="results/figures/shapes_results.png" width="950" alt="Shapes results"></p>

| Model | Background | Circle | Square | Triangle | **mIoU** | Pixel acc. |
|---|---:|---:|---:|---:|---:|---:|
| DeepLabV3 MobileNetV3, from scratch | 0.974 | 0.789 | 0.792 | 0.749 | 0.826 | 0.975 |
| DeepLabV3 MobileNetV3, fine-tuned | 0.988 | 0.900 | 0.895 | 0.865 | **0.912** | 0.989 |
| Mask R-CNN, fine-tuned (section 6) | 0.996 | 0.970 | 0.969 | 0.952 | **0.972** | 0.997 |

<p align="center"><img src="results/figures/shapes_examples.jpg" width="900" alt="Shapes predictions"></p>

**Findings:**

* **Transfer learning helps even for synthetic shapes.** The fine-tuned model is 0.09 mIoU better than the one
  trained from scratch, and its training loss is lower throughout.
* **DeepLabV3's masks have rounded corners and soft edges.** The MobileNetV3 version predicts at 1/16 resolution
  and upsamples bilinearly, so sharp corners (squares, triangle tips) are lost. Triangles, with the sharpest
  corners, score lowest.
* **A BatchNorm pitfall, fixed.** The from-scratch model first scored **mIoU 0.228**: in evaluation mode it predicted
  only background, while in training mode it reached 98.8 % pixel accuracy on training images.
  - The cause is torchvision's MobileNetV3, which updates BatchNorm running statistics very slowly (momentum 0.01).
    At the end of training they still reflect the early random weights.
  - Re-estimating them with one pass over the training images ([`recalibrate_batchnorm`](seg11/train.py)) fixed it:
    mIoU 0.826, with no weights changed.
  - The fine-tuned model was barely affected (0.915 before, 0.912 after), because its statistics started from
    sensible pre-trained values.

---

## 6. Task 2: Mask R-CNN

**Mask R-CNN** (He et al., 2017) is Faster R-CNN (Tutorial 8) plus a branch that predicts a pixel mask for every
detected object, so it gives **instance segmentation**:

```mermaid
flowchart LR
    A[Image] --> B["ResNet-50 + FPN<br/>multi-scale features"]
    B --> C["Region Proposal Network<br/>candidate boxes"]
    B --> D
    C --> D["RoIAlign<br/>7×7 (box) / 14×14 (mask)"]
    D --> E["Box head<br/>class + box refinement"]
    D --> F["Mask head<br/>4 × conv3×3 → deconv<br/>28×28 mask per class"]
    E --> G["boxes, labels, scores"]
    F --> H["instance masks"]
```

* **RoIAlign** samples features with bilinear interpolation instead of rounding coordinates, as RoIPool does. This
  is essential for pixel-accurate masks.
* **The mask head predicts one 28 × 28 mask per class.** Only the mask of the predicted class is used, which
  decouples the mask from classification.
* **Loss** = RPN objectness + RPN box + classification + box regression + per-pixel binary cross-entropy of the mask.

### 6.1 Pre-trained Mask R-CNN on Penn-Fudan (zero-shot)

The COCO model's *person* detections are scored against Penn-Fudan's pedestrian instances (mask IoU):

| Model | Images | Mask AP@0.5 | Mask AP@0.75 | Mask AP@[.5:.95] | Recall |
|---|---|---:|---:|---:|---:|
| Mask R-CNN ResNet-50-FPN | all 170 | 0.971 | 0.910 | 0.733 | 0.998 |
| Mask R-CNN ResNet-50-FPN v2 | all 170 | 0.969 | 0.920 | **0.743** | 0.998 |
| Mask R-CNN ResNet-50-FPN v2 | test 34 | 0.982 | 0.938 | 0.755 | 1.000 |

The model finds essentially every labelled pedestrian (recall 0.998). At 0.5 confidence its precision is only
about 0.5, because it also finds the many unlabelled people in the background. The v2 weights, trained with an
improved recipe, give slightly tighter masks (higher AP@0.75).

### 6.2 Mask R-CNN fine-tuned on the shapes dataset

The COCO Mask R-CNN ResNet-50-FPN gets new box and mask predictors for 3 classes plus background (43.9 M
parameters). It is trained for 8 epochs at 320 px (SGD, cosine learning rate), which takes 37 minutes on a CPU.

| Mask AP@0.5 | Mask AP@0.75 | **Mask AP@[.5:.95]** | Precision / recall @ 0.5 conf. | Inference |
|---:|---:|---:|---:|---:|
| 1.000 | 1.000 | **0.970** | 1.00 / 1.00 | 0.38 s / image |

Every one of the 70 test shapes is found and correctly classified, with no false positives. Merged into a class
map, its masks reach **mIoU 0.972**, clearly better than DeepLabV3 (0.912). The reason is how each model predicts
masks:
* Mask R-CNN predicts each mask inside a tight box, at 28 × 28 for that object alone, so small objects keep their
  shape and corners.
* DeepLabV3 predicts the whole image at 1/16 resolution and smooths corners when it upsamples.

On the other hand, DeepLabV3 needs no boxes and was about 3× faster to train here (11 vs 37 minutes).

---

## 7. Both tasks on my own annotated photos

### The dataset

I photographed a **blue marker** with my phone and annotated it in **LabelMe**. The photos cover very
different backgrounds: paper, chair fabric, a glass table, a keyboard, an electronics trainer board, a robot kit,
and in my hand. Each photo has one marker.
* Most markers are outlined with polygons; some with rotated or plain rectangles.
* [`tools/convert_labelme.py`](tools/convert_labelme.py) applies each photo's EXIF orientation, as LabelMe displays
  it, and resizes the photos from 4000 × 3000 to 640 × 480.
* It then writes Pascal VOC boxes, class masks and instance masks.
* The dataset itself is private and is not included in this repository; only the sample gallery below is shown.
* The split is Tutorial 8's 80 / 20 split (seed 42).

<p align="center"><img src="results/figures/blue_marker_samples.jpg" width="900" alt="Sample photos from my dataset with their LabelMe annotations"></p>
<p align="center"><em>Sample photos from my dataset with their LabelMe annotations (orange).</em></p>

```bash
python tools/convert_labelme.py --src "path/to/image data set" --out data/blue_marker --max-side 640
python scripts/06_own_dataset_blue_marker.py
```

### What happens

1. **Pre-trained DeepLabV3-ResNet-101, no training.** A marker is not one of the 21 VOC classes. The model labels
   **93.2 % of the marker pixels as background** and 6.5 % as *aeroplane*, so it cannot find the marker as it is.
2. **DeepLabV3-MobileNetV3, fine-tuned** for background / Blue Marker. It trains for 40 epochs on random 480 × 480
   crops and is tested on the full photos. BatchNorm is recalibrated as in section 5.
3. **Mask R-CNN ResNet-50-FPN, fine-tuned** for one class. It trains for 8 epochs at 480–640 px.

| Model | Marker IoU | Marker Dice | Precision | Recall | Mask AP@0.5 | Mask AP@[.5:.95] | CPU training |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepLabV3 ResNet-101, pre-trained only | – | – | – | – | – | – | – |
| DeepLabV3 MobileNetV3, fine-tuned | 0.783 | 0.878 | 0.899 | 0.859 | – | – | 22 min |
| **Mask R-CNN ResNet-50-FPN, fine-tuned** | **0.803** | **0.891** | **0.924** | **0.860** | **0.995** | **0.583** | 17 min |

The first row is blank because the pre-trained model has no marker class. Pixel scores are over all test photos;
mask AP is per object.

<p align="center"><img src="results/figures/own_dataset_blue_marker.jpg" width="900" alt="Own dataset predictions"></p>

**Findings:**

* **Both models learn the new object.** Mask R-CNN finds every test marker: mask AP@0.5 = 0.995 and
  recall 1.0. A few extra low-confidence detections bring its precision at 0.5 confidence to 0.77.
* **The two models fail in different ways.**
  - DeepLabV3 missed one marker completely (IoU 0.00). That marker is small and far from the
    camera, in the middle of a chair seat, and DeepLabV3 predicts at 1/16 resolution, so a thin far-away object
    almost disappears.
  - Mask R-CNN found that same marker (score 0.71), because it works on object proposals at several scales.
* **The strict mask scores (AP@0.75 = 0.69) are partly limited by the annotations.** Some markers are labelled with
  rectangles, not polygons. Those boxes include background around the marker, while both models
  predict the marker's real outline. Rows 2 and 5 of the figure show this. Re-annotating them as polygons would
  give fairer IoU numbers.

---

## 8. Getting started

### Installation

```bash
git clone https://github.com/Shoaib-Ahmad13/tutorial-11-segmentation-pytorch.git
cd tutorial-11-segmentation-pytorch
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Reproduce

```bash
python tools/download_pennfudan.py                           # Penn-Fudan (~50 MB)
python tools/make_synthetic_dataset.py --out data/shapes     # shapes + masks (seed 0, same as Tutorial 8)

bash scripts/run_all.sh                     # everything (~2.5 h on a 2-core CPU)

python scripts/01_deeplabv3_handout.py      # handout only (< 1 min)
python scripts/02_pretrained_on_pennfudan.py   # Task 1 (A), ~60 min
python scripts/03_finetune_deeplab_shapes.py   # Task 1 (B), ~25 min
python scripts/04_mask_rcnn.py                 # Task 2, ~40 min
python scripts/06_own_dataset_blue_marker.py   # both tasks on my own photos, ~40 min
python scripts/05_make_figures.py
pytest -q
```

Pre-trained weights are downloaded by torchvision on first use. The fine-tuned DeepLabV3 weights are in
`results/models/` (half precision). The fine-tuned Mask R-CNN (176 MB) is over GitHub's file-size limit;
`scripts/04_mask_rcnn.py` re-creates it.

---

## 9. Project structure

```
tutorial-11-segmentation-pytorch/
├── seg11/                         # Python package
│   ├── data.py                    # Penn-Fudan and shapes loaders (semantic + instance masks), Tutorial 8 split
│   ├── models.py                  # pre-trained models, VOC classes/palette, decode_segmentation, fine-tuning heads
│   ├── metrics.py                 # IoU / Dice / pixel accuracy, COCO-style mask AP
│   ├── train.py                   # DeepLabV3 and Mask R-CNN training, inference, BatchNorm recalibration
│   └── utils.py
├── scripts/                       # one script per experiment + run_all.sh
├── notebooks/tutorial11_segmentation.ipynb
├── results/
│   ├── figures/                   # all figures in this README
│   ├── metrics/                   # JSON results of every run
│   └── models/                    # fine-tuned DeepLabV3 weights
├── tools/                         # LabelMe converter, shapes generator (now with masks), Penn-Fudan download, notebook builder
├── tests/test_seg11.py
└── requirements.txt
```

---

## 10. Notes on the handout and limitations

* **DeepLabV3 vs DeepLabV3+.** The handout's title says *DeepLabV3+*, which adds an encoder–decoder that merges
  low-level features for sharper edges. The code loads torchvision's **DeepLabV3**, which has no decoder. This
  repository uses DeepLabV3, as the code does.
* **What the weights were trained on.** The handout's comment says "pretrained on COCO". More precisely, the weights
  were trained on a COCO subset using only the **20 Pascal VOC categories**, which is why the output has 21
  classes and the VOC palette fits.
* **Deprecated argument.** `pretrained=True` is deprecated in torchvision; `weights=...` is used instead.
* **Penn-Fudan has incomplete labels.** Precision on Penn-Fudan is underestimated because unlabelled people count
  as false positives.
* **Small test sets.** The shapes test set (30 images) is small and synthetic. Near-perfect scores there show that
  the pipeline works, not how well it handles real-world images.

---

## 11. References

1. L.-C. Chen, G. Papandreou, F. Schroff and H. Adam, "Rethinking Atrous Convolution for Semantic Image Segmentation," arXiv:1706.05587, 2017.
2. L.-C. Chen *et al.*, "Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation" (DeepLabV3+), *ECCV*, 2018.
3. K. He, G. Gkioxari, P. Dollár and R. Girshick, "Mask R-CNN," *ICCV*, 2017.
4. J. Long, E. Shelhamer and T. Darrell, "Fully Convolutional Networks for Semantic Segmentation," *CVPR*, 2015.
5. A. Howard *et al.*, "Searching for MobileNetV3" (LR-ASPP), *ICCV*, 2019.
6. L. Wang, J. Shi, G. Song and I. Shen, "Object Detection Combining Recognition and Segmentation" (Penn-Fudan database), *ACCV*, 2007.
7. [torchvision segmentation models](https://pytorch.org/vision/stable/models.html#semantic-segmentation) and [Mask R-CNN](https://pytorch.org/vision/stable/models.html#object-detection-instance-segmentation-and-person-keypoint-detection).

---

<div align="center">

**Author:** Muhammad Ahmad Shoaib · RAI-833 Deep Learning

</div>
