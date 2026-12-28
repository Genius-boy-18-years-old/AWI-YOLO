"""Independent paired DroneVehicle XML/OBB dataset; never changes source images or labels."""

from collections import Counter
from pathlib import Path
import random
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import LOGGER, YAML
from ultralytics.utils.ops import regularize_rboxes, xyxyxyxy2xywhr
from ultralytics.utils.patches import imread


def read_pair_config(path):
    """Resolve paths against the YAML, never download or extract data automatically."""
    path = Path(path).resolve()
    data = YAML.load(path)
    root = Path(data.get("path", path.parent))
    if not root.is_absolute():
        root = path.parent / root
    data["path"] = str(root.resolve())
    for split in ("train", "val", "test"):
        if split not in data:
            continue
        for key in (split, f"{split}_ir", f"{split}_labels"):
            if key not in data:
                raise ValueError(f"Missing paired dataset field: {key}")
            p = Path(data[key])
            data[key] = str((p if p.is_absolute() else root / p).resolve())
            if not Path(data[key]).is_dir():
                raise FileNotFoundError(f"{key}: {data[key]}; extract DroneVehicle and update {path}")
    if not all(s in data for s in ("train", "val")):
        raise ValueError("Both train and val paired splits are required")
    if Path(data["train"]) == Path(data["val"]) or Path(data["train_ir"]) == Path(data["val_ir"]):
        raise ValueError("Train and val directories must be different")
    data["names"] = dict(enumerate(data["names"])) if isinstance(data["names"], list) else data["names"]
    if sorted(data["names"]) != list(range(len(data["names"]))):
        raise ValueError("Class IDs must be contiguous from zero")
    data["nc"] = len(data["names"])
    data["yaml_file"] = str(path)
    if data.get("channels") != 4 or data.get("box_format") != "obb":
        raise ValueError("This dataset requires channels: 4 and box_format: obb")
    if data.get("label_format") != "dronevehicle_xml" or data.get("label_reference") not in {"rgb", "ir"}:
        raise ValueError("Set label_format: dronevehicle_xml and an explicit label_reference: rgb or ir")
    border = data.get("crop_border", 0)
    if type(border) is not int or border < 0:
        raise ValueError("crop_border must be a non-negative integer number of pixels per side")
    if "input_shape" in data:
        shape = data["input_shape"]
        if not isinstance(shape, (list, tuple)) or len(shape) != 2 or any(type(v) is not int or v <= 0 or v % 32 for v in shape):
            raise ValueError("input_shape must be [height, width], both positive multiples of 32")
    return data


def read_xml_boxes(path, data):
    """Keep polygon vertices; convert original axis-aligned boxes to four corners."""
    root = ET.parse(path).getroot()
    width, height = int(root.findtext("size/width")), int(root.findtext("size/height"))
    classes, polygons, counts = [], [], Counter()
    name_to_id = {name: key for key, name in data["names"].items()}
    for obj in root.findall("object"):
        name = obj.findtext("name", "").strip()
        if name in data.get("ignore_classes", []):
            counts["ignored_class"] += 1
            continue
        canonical = data.get("class_aliases", {}).get(name, name)
        if canonical not in name_to_id:
            raise ValueError(f"Unknown category {name!r} in {path}; configure class_aliases or ignore_classes")
        counts["class_alias"] += int(canonical != name)
        polygon, box = obj.find("polygon"), obj.find("bndbox")
        if polygon is not None:
            points = [[float(polygon.findtext(f"x{i}")), float(polygon.findtext(f"y{i}"))] for i in range(1, 5)]
            counts["polygon"] += 1
        elif box is not None:
            x1, y1, x2, y2 = [float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            counts["axis_aligned_box"] += 1
        elif obj.find("point") is not None and data.get("skip_point_annotations", False):
            counts["skipped_point"] += 1
            continue
        else:
            raise ValueError(f"Unsupported box annotation in {path}")
        points = np.asarray(points, dtype=np.float32)
        if not np.isfinite(points).all():
            raise ValueError(f"Non-finite polygon in {path}")
        if cv2.contourArea(cv2.convexHull(points)) <= 0:
            if data.get("skip_degenerate_annotations", False):
                counts["skipped_degenerate"] += 1
                continue
            raise ValueError(f"Degenerate polygon in {path}")
        polygons.append(points)
        classes.append(name_to_id[canonical])
    return (height, width), np.asarray(classes, dtype=np.float32).reshape(-1, 1), np.asarray(polygons, dtype=np.float32).reshape(-1, 4, 2), counts


def pack_pair(rgb_path, ir_path):
    """Decode uint8 RGB plus grayscale IR as [R,G,B,IR], with no channel reversal later."""
    rgb = imread(str(rgb_path), flags=cv2.IMREAD_COLOR)
    ir = imread(str(ir_path), flags=cv2.IMREAD_UNCHANGED)
    if rgb is None or ir is None:
        raise ValueError(f"Cannot decode pair: {rgb_path}, {ir_path}")
    if rgb.dtype != np.uint8 or ir.dtype != np.uint8:
        raise ValueError("This DroneVehicle loader expects uint8 data; 16-bit IR requires explicit calibration")
    if ir.ndim == 3:
        ir = ir[..., 0] if ir.shape[2] == 1 else cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY)
    if rgb.shape[:2] != ir.shape:
        raise ValueError(f"Pair dimensions differ: {rgb.shape}, {ir.shape}; registration is required")
    return np.concatenate((rgb[..., ::-1], ir[..., None]), axis=2)


def letterbox_pair(image, polygons, size):
    """One geometric transform shared by all four channels and all box vertices."""
    height, width = image.shape[:2]
    out_h, out_w = (size, size) if isinstance(size, int) else size
    ratio = min(out_h / height, out_w / width)
    # Warp with a single isotropic affine map, avoiding separate modality transforms.
    left, top = (out_w - width * ratio) / 2, (out_h - height * ratio) / 2
    matrix = np.asarray([[ratio, 0, left], [0, ratio, top]], dtype=np.float32)
    if (height, width) != (out_h, out_w):
        image = cv2.warpAffine(image, matrix, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=(114,) * 4)
    polygons = polygons * ratio + np.asarray([left, top], dtype=np.float32)
    return image, polygons, ((ratio, ratio), (left, top))


def crop_obb_annotations(shape, classes, polygons, border):
    """Translate OBB vertices into the crop; intersect edge objects with the visible region.

    Fully contained quadrilaterals retain all four original vertices. Partially
    visible polygons are intersected geometrically, then refit to an OBB. Do not
    clamp each vertex independently: that would distort rotated edge objects.
    """
    height, width = shape[0] - 2 * border, shape[1] - 2 * border
    if min(height, width) <= 0:
        raise ValueError(f"crop_border={border} removes the entire image of shape {shape}")
    if not border:
        return shape, classes, polygons, Counter()
    window = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    kept_classes, kept_polygons, audit = [], [], Counter()
    for cls, polygon in zip(classes, polygons - border):
        if (polygon >= 0).all() and (polygon <= [width, height]).all():
            clipped = polygon
        else:
            area, intersection = cv2.intersectConvexConvex(cv2.convexHull(polygon), window)
            if intersection is None or area <= 1e-6:
                audit["crop_removed_boxes"] += 1
                continue
            clipped = cv2.boxPoints(cv2.minAreaRect(intersection))
            audit["crop_clipped_boxes"] += 1
        kept_classes.append(cls)
        kept_polygons.append(clipped)
    return (height, width), np.asarray(kept_classes, np.float32).reshape(-1, 1), np.asarray(kept_polygons, np.float32).reshape(-1, 4, 2), audit


def polygons_to_obb(polygons):
    """Canonical [0, pi/2) angles across OpenCV 4/5 minAreaRect conventions."""
    if not len(polygons):
        return np.empty((0, 5), np.float32)
    boxes = torch.from_numpy(xyxyxyxy2xywhr(polygons).astype(np.float32))
    return regularize_rboxes(boxes).numpy()


class DroneVehicleRGBIRDataset(Dataset):
    """Fixed-shape paired batches with optional border crop, shared flips and RGB-only HSV.

    No independent mosaic/affine pipelines are used. XMLs are parsed in memory;
    native OBB xywhr conversion happens after the shared geometric transform.
    """

    rect = False
    mosaic = False
    collate_fn = staticmethod(YOLODataset.collate_fn)

    def __init__(self, data, split="train", imgsz=640, augment=False, hyp=None, fraction=1.0):
        self.data, self.imgsz, self.augment, self.hyp = data, imgsz, augment, hyp
        self.border = data.get("crop_border", 0)
        self.input_shape = tuple(data.get("input_shape", (imgsz, imgsz)))
        def index_images(folder):
            result = {}
            for path in sorted(Path(folder).rglob("*")):
                if ".ipynb_checkpoints" in path.relative_to(folder).parts or not path.is_file():
                    continue
                if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
                    continue
                if path.stem in result:
                    raise ValueError(f"Duplicate pair ID: {path.stem} in {folder}")
                result[path.stem] = path
            return result
        rgb, ir = index_images(data[split]), index_images(data[f"{split}_ir"])
        if not rgb or not ir or rgb.keys() != ir.keys():
            rgb_only = sorted(rgb.keys() - ir.keys())
            ir_only = sorted(ir.keys() - rgb.keys())
            raise ValueError(
                f"{split}: empty or unpaired images\n"
                f"RGB directory ({len(rgb)} images): {data[split]}\n"
                f"IR directory ({len(ir)} images): {data[f'{split}_ir']}\n"
                f"Missing IR counterparts ({len(rgb_only)}), RGB-only IDs: {rgb_only[:10]}\n"
                f"Missing RGB counterparts ({len(ir_only)}), IR-only IDs: {ir_only[:10]}\n"
                "Restore the original paired image or correct its filename/path. "
                "Pairing is by filename stem; no sample is silently dropped."
            )
        self.records, self.labels, self.im_files = [], [], []
        self.audit = Counter()
        ids = sorted(rgb)
        if not 0 < fraction <= 1:
            raise ValueError("fraction must be in (0, 1]")
        ids = ids[:max(1, round(len(ids) * fraction))]
        for key in ids:
            path = Path(data[f"{split}_labels"]) / f"{key}.xml"
            if not path.is_file():
                raise FileNotFoundError(f"Pair {key} has no reference XML: {path}")
            shape, cls, polygons, counts = read_xml_boxes(path, data)
            self.audit.update(counts)
            cropped_shape, cls, polygons, crop_counts = crop_obb_annotations(shape, cls, polygons, self.border)
            if "expected_crop_shape" in data and cropped_shape != tuple(data["expected_crop_shape"]):
                raise ValueError(f"{path}: crop gives {cropped_shape}, expected {data['expected_crop_shape']}; check for double cropping")
            self.audit.update(crop_counts)
            self.records.append((rgb[key], ir[key], shape, cls, polygons))
            self.im_files.append(str(rgb[key]))
            boxes = polygons_to_obb(polygons)
            boxes[:, :4] /= np.asarray([cropped_shape[1], cropped_shape[0], cropped_shape[1], cropped_shape[0]])
            self.labels.append({"cls": cls, "bboxes": boxes[:, :4], "im_file": str(rgb[key])})
        self.audit["pairs"] = len(self.records)
        self.audit["boxes"] = sum(len(record[3]) for record in self.records)
        LOGGER.info(f"DroneVehicle {split}, reference={data['label_reference']}, OBB: {dict(self.audit)}")
        LOGGER.info(f"Paired input HxW={self.input_shape}, border crop={self.border}px/side (source files unchanged)")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        rgb, ir, shape, cls, polygons = self.records[index]
        image = pack_pair(rgb, ir)
        if image.shape[:2] != shape:
            raise ValueError(f"XML dimensions {shape} disagree with image {image.shape[:2]}: {rgb}")
        if self.border:
            image = image[self.border:-self.border, self.border:-self.border]
        cropped_shape = image.shape[:2]
        image, polygons, ratio_pad = letterbox_pair(image, polygons.copy(), self.input_shape)
        out_h, out_w = self.input_shape
        if self.augment:
            if random.random() < getattr(self.hyp, "fliplr", 0.5):
                image = np.fliplr(image)
                polygons[..., 0] = out_w - polygons[..., 0]
            if random.random() < getattr(self.hyp, "flipud", 0.0):
                image = np.flipud(image)
                polygons[..., 1] = out_h - polygons[..., 1]
            # Only RGB gets color augmentation. IR remains a grayscale intensity channel.
            rgb_image = np.ascontiguousarray(image[..., :3])
            hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV).astype(np.float32)
            gains = np.random.uniform(-1, 1, 3) * [getattr(self.hyp, k, 0) for k in ("hsv_h", "hsv_s", "hsv_v")]
            hsv[..., 0] = (hsv[..., 0] + gains[0] * 180) % 180
            hsv[..., 1:] = np.clip(hsv[..., 1:] * (1 + gains[1:]), 0, 255)
            image = np.ascontiguousarray(image)
            image[..., :3] = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        boxes = polygons_to_obb(polygons)
        boxes[:, :4] /= np.asarray([out_w, out_h, out_w, out_h])  # angle stays in radians
        return {
            "img": torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
            "cls": torch.from_numpy(cls.copy()), "bboxes": torch.from_numpy(boxes),
            "batch_idx": torch.zeros(len(cls), dtype=torch.float32),
            "im_file": str(rgb), "ir_file": str(ir),
            "ori_shape": cropped_shape, "resized_shape": self.input_shape, "ratio_pad": ratio_pad,
        }

    def close_mosaic(self, hyp):
        """Compatibility hook; this paired dataset never enables mosaic."""
        self.mosaic = False
