"""VisDrone validation: COCO area ranges with Ultralytics-native AP (no COCOeval).

python val_visdrone_native_scale.py --weights runs/AWI-YOLO/weights/best.pt
python val_visdrone_native_scale.py --weights /path/to/final/best.pt --data /path/to/visdrone.yaml

Only validates; never trains. Supports axis-aligned detect models, not OBB.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
# 修改这里或使用 --weights；两种方式都支持。
MODEL_WEIGHTS = ROOT / "runs" / "AWI-YOLO" / "weights" / "best.pt"
DATA_ROOT = ROOT / "data"
OUTPUT_DIR = ROOT / "runs" / "val_visdrone_native_scale"
NAMES = ("pedestrian", "people", "bicycle", "car", "van", "truck",
         "tricycle", "awning-tricycle", "bus", "motor")
# COCOeval areaRng 的两个端点均包含；边界目标会属于相邻两组。
AREA_RANGES = {"all": (0.0, float("inf")), "small": (0.0, 32.0**2),
               "medium": (32.0**2, 96.0**2), "large": (96.0**2, float("inf"))}
METRIC_COLUMNS = ("Precision(%)", "Recall(%)", "AP50(%)", "AP50-95(%)", "AP75(%)")
OVERALL_COLUMNS = ("Precision(%)", "Recall(%)", "mAP50(%)", "mAP50-95(%)")
VAL_SPLIT = "VisDrone2019-DET-val"


def check_val_data(data_root, split=VAL_SPLIT):
    """Reject missing labels rather than silently evaluating them as backgrounds."""
    split_dir = data_root / split
    images_dir = split_dir / "images"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"未找到验证集图片目录: {images_dir}")
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not images:
        raise ValueError(f"验证集目录没有图片: {images_dir}")
    labels = [split_dir / "labels" / f"{p.stem}.txt" for p in images]
    missing = [p for p in labels if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"缺少 {len(missing)} 个 YOLO 标签，例如: {missing[0]}\n"
            f"请先将 {split} 的 annotations 转换为 YOLO labels。"
        )
    if not any(p.read_text(encoding="utf-8").strip() for p in labels):
        raise ValueError("验证集标签全部为空，无法计算有效的检测指标。")
    return images_dir, len(images)


def native_pairs(iou, pred_cls, target_cls, thresholds):
    """Return GT indices per detection/IoU using the local native greedy matching rule.

    Mirrors BaseValidator.match_predictions(use_scipy=False), including np.unique
    ordering. Kept separately because the native public result only contains TP flags.
    Tests compare this function directly with the installed native matcher.
    """
    iou = np.asarray(iou) * (np.asarray(target_cls)[:, None] == np.asarray(pred_cls)[None, :])
    matched = np.full((len(pred_cls), len(thresholds)), -1, dtype=np.int64)
    for j, threshold in enumerate(thresholds):
        pairs = np.array(np.nonzero(iou >= threshold)).T
        if len(pairs) > 1:
            pairs = pairs[iou[pairs[:, 0], pairs[:, 1]].argsort()[::-1]]
            pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
            pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
        if len(pairs):
            matched[pairs[:, 1], j] = pairs[:, 0]
    return matched


def box_areas(boxes):
    """Area in native image pixels, never in the resized network input."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    wh = np.maximum(boxes[:, 2:] - boxes[:, :2], 0)
    return wh[:, 0] * wh[:, 1]


def scale_matches(iou, pred_cls, target_cls, pred_area, target_area, bounds, thresholds):
    """Native matches, with per-IoU out-of-scale ignore masks.

    In-range GT has priority. Remaining detections can match out-of-range GT once
    (native greedy matching); those matches are ignored. Other unmatched detections
    are ignored only when their predicted area is outside this range. A TP is kept
    according to its GT area, even if its predicted area falls outside the range.
    This is an explicitly defined native extension, not official COCO AP_S/M/L.
    """
    lower, upper = bounds
    active_gt = (target_area >= lower) & (target_area <= upper)
    in_indices = np.flatnonzero(active_gt)
    out_indices = np.flatnonzero(~active_gt)
    pairs = native_pairs(iou[active_gt], pred_cls, target_cls[active_gt], thresholds)
    tp = pairs >= 0
    ignore = np.zeros_like(tp)
    for j, threshold in enumerate(thresholds):
        remaining = np.flatnonzero(~tp[:, j])
        if len(out_indices) and len(remaining):
            out_pairs = native_pairs(iou[np.ix_(out_indices, remaining)], pred_cls[remaining],
                                     target_cls[out_indices], [threshold])
            ignore[remaining[out_pairs[:, 0] >= 0], j] = True
        outside_pred = (pred_area < lower) | (pred_area > upper)
        ignore[:, j] |= (~tp[:, j]) & outside_pred
    return tp, ignore, target_cls[in_indices]


class NativeScaleAccumulator:
    """Accumulate once; delegate all PR/AP integration to native ap_per_class."""

    def __init__(self, names, thresholds):
        self.names = dict(names)
        self.thresholds = np.asarray(thresholds)
        self.stats = {scale: [] for scale in AREA_RANGES}
        self.images = 0

    def add(self, pred, target, iou, native_tp):
        self.images += 1
        conf = np.asarray(pred["conf"])
        pc = np.asarray(pred["cls"])
        tc = np.asarray(target["cls"])
        pa, ta = box_areas(pred["bboxes"]), box_areas(target["bboxes"])
        self.stats["all"].append((native_tp, np.zeros_like(native_tp), conf, pc, tc))
        for scale, bounds in AREA_RANGES.items():
            if scale == "all":
                continue
            tp, ignore, selected_gt = scale_matches(iou, pc, tc, pa, ta, bounds, self.thresholds)
            self.stats[scale].append((tp, ignore, conf, pc, selected_gt))

    def summarize(self):
        from ultralytics.utils.metrics import ap_per_class

        rows, native_arrays = [], {}
        total = sum(len(s[4]) for s in self.stats["all"])
        if not total:
            raise ValueError("没有有效 GT，不能生成可用于论文的 AP 结果。")
        for scale, samples in self.stats.items():
            tp, ignore, conf, pc, tc = (np.concatenate([s[k] for s in samples], axis=0) for k in range(5))
            classes = np.unique(tc).astype(int)
            ap = np.zeros((len(classes), len(self.thresholds)))
            p = r = np.zeros(len(classes))
            if len(classes):
                if scale == "all":
                    result = ap_per_class(tp, conf, pc, tc, names=self.names)
                    p, r, ap = result[2], result[3], result[5]
                else:
                    # The ignore set depends on IoU; a single common filter is incorrect.
                    for j in range(len(self.thresholds)):
                        keep = ~ignore[:, j]
                        result = ap_per_class(tp[keep, j:j + 1], conf[keep], pc[keep], tc, names=self.names)
                        if not np.array_equal(result[6], classes):
                            raise RuntimeError("原生 AP 类别顺序发生变化。")
                        ap[:, j] = result[5][:, 0]
                        if j == 0:
                            p, r = result[2], result[3]
            native_arrays[scale] = {"classes": classes, "p": p, "r": r, "ap": ap}
            for class_id in [None, *self.names]:
                selected = tc if class_id is None else tc[tc == class_id]
                index = np.arange(len(classes)) if class_id is None else np.flatnonzero(classes == class_id)
                values = None
                if len(index):
                    values = [p[index].mean(), r[index].mean(), ap[index, 0].mean(), ap[index].mean(),
                              ap[index, int(np.argmin(abs(self.thresholds - 0.75)))].mean()]
                rows.append({"Scale": scale, "Class": "all" if class_id is None else self.names[class_id],
                             "GT": int(len(selected)),
                             "Images_with_GT": sum(bool(len(s[4])) if class_id is None
                                                   else bool(np.any(s[4] == class_id)) for s in samples),
                             "Share_of_all_GT(%)": len(selected) / total * 100,
                             **{key: None if values is None else float(values[i] * 100)
                                for i, key in enumerate(METRIC_COLUMNS)}})
        return rows, native_arrays


def make_validator_class(base_validator=None):
    """Lazy import so CLI --help does not load custom CUDA operators."""
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.utils.metrics import box_iou

    class NativeScaleValidator(base_validator or DetectionValidator):
        def init_metrics(self, model):
            super().init_metrics(model)
            if tuple(self.names.values()) != NAMES:
                raise ValueError(f"要求 VisDrone 10 类 detect 权重，当前类别为 {self.names}")
            self.scale_accumulator = NativeScaleAccumulator(self.names, self.iouv.cpu().numpy())
            self.label_digest = hashlib.sha256()

        def _process_batch(self, preds, batch):
            # Overall TP flags are produced by the actual parent validator, not a replacement.
            result = super()._process_batch(preds, batch)
            iou = box_iou(batch["bboxes"], preds["bboxes"]).cpu().numpy()
            pred = {key: preds[key].detach().cpu().numpy() for key in ("cls", "conf", "bboxes")}
            target = {key: batch[key].detach().cpu().numpy() for key in ("cls", "bboxes")}
            self.scale_accumulator.add(pred, target, iou, result["tp"])
            return result

        def update_metrics(self, preds, batch):
            # Fingerprint labels actually loaded by the native data loader, including empty images.
            for si, name in enumerate(batch["im_file"]):
                select = batch["batch_idx"] == si
                self.label_digest.update(json.dumps([str(name), batch["ori_shape"][si]]).encode("utf-8"))
                for key in ("cls", "bboxes"):
                    self.label_digest.update(batch[key][select].detach().cpu().numpy().tobytes())
            super().update_metrics(preds, batch)

        def get_stats(self):
            self.scale_rows, arrays = self.scale_accumulator.summarize()
            stats = super().get_stats()
            all_arrays = arrays["all"]
            if not np.array_equal(all_arrays["classes"], self.metrics.ap_class_index):
                raise RuntimeError("全部尺度与原生评价的类别索引不一致，停止输出。")
            differences = []
            for key, native in (("p", self.metrics.box.p), ("r", self.metrics.box.r),
                                ("ap", self.metrics.box.all_ap)):
                np.testing.assert_allclose(all_arrays[key], native, rtol=0, atol=1e-12,
                                           err_msg="全部尺度必须与本次原生评价一致")
                differences.append(float(np.max(np.abs(all_arrays[key] - native))))
            self.native_max_abs_difference = max(differences)
            self.source_gt_hash = self.label_digest.hexdigest()
            return stats

        def eval_json(self, stats):
            # Never let a COCO/LVIS JSON evaluator overwrite the native overall numbers.
            return stats

    return NativeScaleValidator


def local_path(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def parse_args(argv=None, *, default_weights=MODEL_WEIGHTS, default_project=OUTPUT_DIR, default_batch=16):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, default=default_weights)
    p.add_argument("--data", type=Path, help="已有 YOLO 数据 YAML；固定使用其中的 val 划分")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT,
                   help="无 --data 时，使用其下 VisDrone2019-DET-val/images")
    p.add_argument("--project", type=Path, default=default_project)
    p.add_argument("--name", help="输出子目录，重名自动编号，不覆盖旧结果")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=default_batch, help="验证 batch，默认 %(default)s")
    p.add_argument("--device", default="0", help="0 / 0,1 / cpu")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.7, help="NMS IoU；不是 AP 匹配阈值")
    p.add_argument("--max-det", type=int, default=300)
    p.add_argument("--half", action="store_true", help="默认 FP32，使用自定义算子时建议保留默认")
    p.add_argument("--rect", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--plots", action="store_true", help="保存原生总体 PR 曲线等；默认不绘图")
    p.add_argument("--save-json", action="store_true", help="另存预测 JSON，不调用 COCOeval")
    args = p.parse_args(argv)
    if min(args.imgsz, args.batch, args.max_det) <= 0 or args.workers < 0:
        p.error("imgsz/batch/max-det 必须大于 0，workers 必须非负")
    if not (0 <= args.conf <= 1 and 0 <= args.iou <= 1):
        p.error("conf/iou 必须位于 [0, 1]")
    if args.name and (args.name in {".", ".."} or any(c in args.name for c in '/\\:*?"<>|')):
        p.error("name 必须是单个合法目录名")
    return args


def reserve_output(project, name):
    project.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        candidate = project / (name if index == 1 else f"{name}_{index}")
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            index += 1


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None, *, default_weights=MODEL_WEIGHTS, default_project=OUTPUT_DIR, default_batch=16,
         scale_metrics_filename="scale_metrics_native.csv"):
    args = parse_args(argv, default_weights=default_weights, default_project=default_project,
                      default_batch=default_batch)
    weights = local_path(args.weights)
    if not weights.is_file() or weights.suffix.lower() != ".pt":
        raise FileNotFoundError(f"需要已有的本地 .pt 权重：{weights}")
    if args.data and not local_path(args.data).is_file():
        raise FileNotFoundError(f"数据 YAML 不存在：{local_path(args.data)}")
    expected_images = None
    if not args.data:
        images, expected_images = check_val_data(local_path(args.data_root), VAL_SPLIT)

    import torch
    import yaml
    from ultralytics import YOLO, __version__

    model = YOLO(str(weights))
    if model.task != "detect":
        raise ValueError("此脚本只支持水平框 detect 模型；DOTA/DroneVehicle OBB 需要独立的旋转框评价适配。")
    names = tuple(model.names.values()) if isinstance(model.names, dict) else tuple(model.names)
    if names != NAMES:
        raise ValueError(f"权重不是预期类别顺序的 VisDrone 模型：{names}")
    output = reserve_output(local_path(args.project), args.name or f"{weights.parent.parent.name}_val")
    if args.data:
        data_file = local_path(args.data)
    else:
        data_file = output / "validation_data.yaml"
        data_file.write_text("# Validation only. This script never trains.\n" + yaml.safe_dump({
            "path": str(local_path(args.data_root)),
            "train": str(images),  # Ultralytics requires this key, but only val is evaluated.
            "val": str(images), "names": dict(enumerate(NAMES)),
        }, allow_unicode=True), encoding="utf-8")
    captured = {}

    def capture(validator):
        captured["validator"] = validator

    model.add_callback("on_val_end", capture)
    metrics = model.val(validator=make_validator_class(model._smart_load("validator")),
                        data=str(data_file), split="val",
                        imgsz=args.imgsz, batch=args.batch, device=args.device, workers=args.workers,
                        conf=args.conf, iou=args.iou, max_det=args.max_det, half=args.half, rect=args.rect,
                        augment=False, single_cls=False, agnostic_nms=False, classes=None, fraction=1.0,
                        save_json=args.save_json, save_txt=False, save=False, plots=args.plots,
                        project=str(output), name="inference", exist_ok=True, verbose=True)
    validator = captured["validator"]
    if (validator.seen != len(validator.dataloader.dataset)
            or (expected_images is not None and validator.seen != expected_images)):
        raise RuntimeError("实际验证图片数量不一致，停止输出汇总。")
    rows = validator.scale_rows
    summary = [row for row in rows if row["Class"] == "all"]
    scale_rows = [
        {("mAP" + key[2:] if key in {"AP50(%)", "AP50-95(%)", "AP75(%)"} else key): value
         for key, value in row.items()}
        for row in summary
    ]
    write_csv(output / scale_metrics_filename, scale_rows)
    write_csv(output / "class_scale_metrics_native.csv", [r for r in rows if r["Class"] != "all"])
    write_csv(output / "class_metrics_native.csv", [r for r in rows if r["Scale"] == "all" and r["Class"] != "all"])
    write_json(output / "metrics_native.json", {"metric_unit": "percent", "rows": rows,
               "overall_native": {key: float(v) * 100 for key, v in zip(OVERALL_COLUMNS, metrics.mean_results())},
               "overall_check": {"passed": True, "max_abs_difference_0_to_1": validator.native_max_abs_difference},
               "speed_ms_per_image": metrics.speed})
    write_json(output / "protocol_native.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "COCO area ranges + Ultralytics-native AP; not COCOeval or official VisDrone evaluation",
        "weights": str(weights), "weights_sha256": sha256_file(weights),
        "script_sha256": sha256_file(Path(__file__)),
        "ultralytics_version": __version__, "torch_version": torch.__version__,
        "native_code_sha256": {name: sha256_file(ROOT / path) for name, path in {
            "metrics": "ultralytics/utils/metrics.py", "validator": "ultralytics/engine/validator.py",
            "detect_validator": "ultralytics/models/yolo/detect/val.py"}.items()},
        "data_yaml": str(data_file), "data_yaml_sha256": sha256_file(data_file), "split": "val",
        "images": validator.seen, "objects": summary[0]["GT"],
        "loaded_labels_sha256": validator.source_gt_hash,
        "loaded_labels_hash_note": "Includes image paths, original dimensions and preprocessed labels; batch/rect changes may change this hash.",
        "area_source": "Native validator GT XYXY boxes restored and clipped to ORIGINAL image pixel coordinates; float64 area products",
        "area_ranges_inclusive_px2": {key: [lo, None if np.isinf(hi) else hi] for key, (lo, hi) in AREA_RANGES.items()},
        "boundary_note": "Both endpoints inclusive, as COCOeval; exact 1024/9216 areas belong to adjacent scales. No rounding or tolerance added.",
        "matching": "Native IoU-greedy matching, in-range GT first; remaining predictions can match out-of-range GT and be ignored. Unmatched out-of-range predictions ignored, independently at each IoU.",
        "ap": "Local Ultralytics ap_per_class/compute_ap; no COCOeval. Macro-average over classes with GT in each scale. Empty group -> null, missed group with GT -> zero.",
        "precision_recall": "Native max-mean-F1 operating point at IoU 0.5, separately chosen per scale; not fixed conf=0.25; not AR.",
        "iou_thresholds": validator.iouv.cpu().tolist(),
        "inference_settings": {key: getattr(validator.args, key) for key in (
            "imgsz", "batch", "device", "workers", "conf", "iou", "max_det", "half", "rect", "augment",
            "single_cls", "agnostic_nms", "classes")},
        "overall_check_passed": True,
    })
    lines = ["# VisDrone 验证集：原生指标与 COCO 面积分组", "", "所有指标单位为 %；全部行已与同次原生验证逐类别、逐 IoU 校验。", "",
             "| 尺度 | GT | 占比/% | P/% | R/% | mAP50/% | mAP50-95/% | mAP75/% |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary:
        values = [row["Scale"], str(row["GT"]), f'{row["Share_of_all_GT(%)"]:.3f}']
        values += ["—" if row[key] is None else f"{row[key]:.3f}" for key in METRIC_COLUMNS]
        lines.append("| " + " | ".join(values) + " |")
    lines += ["", "采用 COCO 面积区间及原图像素尺度；AP 计算与匹配采用本地 Ultralytics 原生规则。",
              "分尺度忽略策略详见 protocol_native.json。这些结果不标为官方 COCO AP_S/AP_M/AP_L。",
              "新指标不能与此前 COCOeval 分尺度数值直接拼接，基线及改进模型均需使用相同脚本重评。"]
    (output / "结果汇总.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[:10]), flush=True)
    print(f"\n原生指标一致性校验通过。结果目录：{output}", flush=True)
    return output


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    main()
