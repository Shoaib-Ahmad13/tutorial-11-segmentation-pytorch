"""
Generate the synthetic shapes dataset of Tutorials 8/9, now with segmentation masks.

Same generator and seed as Tutorial 8 (tools/make_synthetic_dataset.py there), so the images and boxes are
identical; this version also draws every shape into two PNG masks:

    data/shapes/masks/shape_0000_class.png      pixel = class id (0 background, 1 circle, 2 square, 3 triangle)
    data/shapes/masks/shape_0000_instance.png   pixel = instance id (0 background, 1..N objects)

Original description:

Use it to TEST the training pipeline (a5/a6) before you finish labelling your
own ~150 images. It creates images with circles, squares and triangles on
noisy backgrounds, plus one LabelImg-style .xml file per image:

    data/shapes/
        images/       shape_0000.jpg ...
        annotations/  shape_0000.xml ...

Usage:
    python tools/make_synthetic_dataset.py
    python tools/make_synthetic_dataset.py --num-images 150 --out data/shapes
"""

import argparse
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CLASSES = ["circle", "square", "triangle"]


def random_color(rng):
    return tuple(int(c) for c in rng.integers(30, 230, size=3))


def make_image(rng, size=320, max_objects=4):
    """Returns the image, the (class, box) list and the class / instance masks (same drawing calls, so a later
    shape covers an earlier one in the masks exactly as in the image)."""
    # noisy, slightly blurred background
    bg = rng.integers(60, 200, size=3)
    arr = np.clip(bg + rng.normal(0, 25, (size, size, 3)), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(1.5))
    draw = ImageDraw.Draw(img)
    cls_mask = Image.new("L", (size, size), 0)
    inst_mask = Image.new("L", (size, size), 0)
    dc, di = ImageDraw.Draw(cls_mask), ImageDraw.Draw(inst_mask)

    objects, placed = [], []
    for _ in range(rng.integers(1, max_objects + 1)):
        for _attempt in range(20):  # try to avoid heavy overlaps
            s = int(rng.integers(40, 110))
            x1, y1 = int(rng.integers(0, size - s)), int(rng.integers(0, size - s))
            box = (x1, y1, x1 + s, y1 + s)
            if all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in placed):
                break
        cls = CLASSES[int(rng.integers(len(CLASSES)))]
        color = random_color(rng)
        cid, iid = CLASSES.index(cls) + 1, len(objects) + 1
        if cls == "circle":
            draw.ellipse(box, fill=color, outline=(0, 0, 0), width=2)
            dc.ellipse(box, fill=cid, outline=cid, width=2); di.ellipse(box, fill=iid, outline=iid, width=2)
        elif cls == "square":
            draw.rectangle(box, fill=color, outline=(0, 0, 0), width=2)
            dc.rectangle(box, fill=cid, outline=cid, width=2); di.rectangle(box, fill=iid, outline=iid, width=2)
        else:
            tri = [(box[0] + s / 2, box[1]), (box[0], box[3]), (box[2], box[3])]
            draw.polygon(tri, fill=color, outline=(0, 0, 0))
            dc.polygon(tri, fill=cid, outline=cid); di.polygon(tri, fill=iid, outline=iid)
        placed.append(box)
        objects.append((cls, box))
    return img, objects, cls_mask, inst_mask


def write_voc_xml(path: Path, filename: str, size: int, objects):
    ann = ET.Element("annotation")
    ET.SubElement(ann, "folder").text = "images"
    ET.SubElement(ann, "filename").text = filename
    sz = ET.SubElement(ann, "size")
    for tag, val in (("width", size), ("height", size), ("depth", 3)):
        ET.SubElement(sz, tag).text = str(val)
    for cls, (x1, y1, x2, y2) in objects:
        obj = ET.SubElement(ann, "object")
        ET.SubElement(obj, "name").text = cls
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "0"
        ET.SubElement(obj, "difficult").text = "0"
        bb = ET.SubElement(obj, "bndbox")
        for tag, val in (("xmin", x1), ("ymin", y1), ("xmax", x2), ("ymax", y2)):
            ET.SubElement(bb, tag).text = str(val)
    ET.indent(ann)
    ET.ElementTree(ann).write(path, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description="Create a synthetic Pascal VOC dataset")
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "shapes"))
    p.add_argument("--num-images", type=int, default=150)
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    counts = {c: 0 for c in CLASSES}
    for i in range(args.num_images):
        img, objects, cls_mask, inst_mask = make_image(rng, args.size)
        name = f"shape_{i:04d}"
        img.save(out / "images" / f"{name}.jpg", quality=92)
        cls_mask.save(out / "masks" / f"{name}_class.png")
        inst_mask.save(out / "masks" / f"{name}_instance.png")
        write_voc_xml(out / "annotations" / f"{name}.xml", f"{name}.jpg", args.size, objects)
        for cls, _ in objects:
            counts[cls] += 1
    print(f"Created {args.num_images} images in {out}")
    print("Objects per class:", counts)


if __name__ == "__main__":
    main()
