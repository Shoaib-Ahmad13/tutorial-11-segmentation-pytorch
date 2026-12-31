"""Pre-trained segmentation models (torchvision) and helpers.

torchvision's semantic-segmentation weights were trained on a subset of COCO using only the 20 Pascal VOC
categories (+ background), so every model predicts the 21 VOC classes below.
"""
from __future__ import annotations

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch import nn
from torchvision.models import detection as D
from torchvision.models import segmentation as S

VOC_CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
               "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train",
               "tvmonitor"]
PERSON = VOC_CLASSES.index("person")  # 15

# the handout's Pascal VOC colour palette
VOC_COLORS = np.array([
    [0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0], [0, 0, 128], [128, 0, 128], [0, 128, 128], [128, 128, 128],
    [64, 0, 0], [192, 0, 0], [64, 128, 0], [192, 128, 0], [64, 0, 128], [192, 0, 128], [64, 128, 128],
    [192, 128, 128], [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0], [0, 64, 128]], dtype=np.uint8)


def decode_segmentation(mask: np.ndarray, num_classes: int = 21, colors: np.ndarray = VOC_COLORS) -> np.ndarray:
    """The handout's function: class map (H, W) -> RGB image (H, W, 3)."""
    r = np.zeros_like(mask, dtype=np.uint8); g = np.zeros_like(mask, dtype=np.uint8)
    b = np.zeros_like(mask, dtype=np.uint8)
    for cls in range(num_classes):
        idx = mask == cls
        r[idx], g[idx], b[idx] = colors[cls]
    return np.stack([r, g, b], axis=2)


SEMANTIC_MODELS = {
    "deeplabv3_resnet101": (S.deeplabv3_resnet101, S.DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1),
    "deeplabv3_resnet50": (S.deeplabv3_resnet50, S.DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1),
    "deeplabv3_mobilenet_v3_large": (S.deeplabv3_mobilenet_v3_large,
                                     S.DeepLabV3_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1),
    "fcn_resnet101": (S.fcn_resnet101, S.FCN_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1),
    "fcn_resnet50": (S.fcn_resnet50, S.FCN_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1),
    "lraspp_mobilenet_v3_large": (S.lraspp_mobilenet_v3_large,
                                  S.LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1),
}
LABELS = {"deeplabv3_resnet101": "DeepLabV3 ResNet-101", "deeplabv3_resnet50": "DeepLabV3 ResNet-50",
          "deeplabv3_mobilenet_v3_large": "DeepLabV3 MobileNetV3", "fcn_resnet101": "FCN ResNet-101",
          "fcn_resnet50": "FCN ResNet-50", "lraspp_mobilenet_v3_large": "LR-ASPP MobileNetV3"}

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def load_semantic(name: str) -> nn.Module:
    builder, weights = SEMANTIC_MODELS[name]
    return builder(weights=weights, progress=False).eval()


def preprocess(image: np.ndarray, resize: int | None = 520) -> torch.Tensor:
    """Handout preprocessing (ToTensor + ImageNet Normalize). The torchvision weights were trained with the short
    side resized to 520 px, so that is done too (resize=None reproduces the handout exactly)."""
    x = TF.to_tensor(image)
    if resize:
        x = TF.resize(x, resize, antialias=True)
    return TF.normalize(x, MEAN, STD).unsqueeze(0)


@torch.no_grad()
def predict_semantic(model: nn.Module, image: np.ndarray, resize: int | None = 520):
    """Returns (class map at the original resolution, softmax probabilities (C, H, W))."""
    H, W = image.shape[:2]
    out = model(preprocess(image, resize))["out"]                     # (1, 21, h, w)
    out = nn.functional.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)
    prob = out.softmax(1)[0]
    return prob.argmax(0).numpy(), prob.numpy()


# ------------------------------------------------------------------------------ fine-tuning on our own classes
def build_deeplab_finetune(num_classes: int, backbone: str = "mobilenet_v3_large") -> nn.Module:
    """COCO/VOC-pretrained DeepLabV3 with the last classifier layers replaced for ``num_classes``."""
    name = f"deeplabv3_{backbone}" if backbone != "resnet50" else "deeplabv3_resnet50"
    model = load_semantic(name)
    in_ch = model.classifier[4].in_channels
    model.classifier[4] = nn.Conv2d(in_ch, num_classes, 1)
    if model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(model.aux_classifier[4].in_channels, num_classes, 1)
    return model


# ------------------------------------------------------------------------------ Mask R-CNN (Task 2)
MASKRCNN = {"v1": (D.maskrcnn_resnet50_fpn, D.MaskRCNN_ResNet50_FPN_Weights.COCO_V1),
            "v2": (D.maskrcnn_resnet50_fpn_v2, D.MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1)}
COCO_PERSON = 1


def load_maskrcnn(version: str = "v2", **kw) -> nn.Module:
    builder, weights = MASKRCNN[version]
    return builder(weights=weights, progress=False, **kw).eval()


def build_maskrcnn_finetune(num_classes: int, version: str = "v1", min_size: int = 320, max_size: int = 320):
    """COCO-pretrained Mask R-CNN with new box and mask predictors for ``num_classes`` (incl. background)."""
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

    model = load_maskrcnn(version, min_size=min_size, max_size=max_size)
    in_f = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes)
    in_m = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_m, 256, num_classes)
    return model
