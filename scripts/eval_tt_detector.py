"""Evaluate a trained RF-DETR detector on the TEST split only.

Usage (after downloading the trained weights from Colab):

    python scripts/eval_tt_detector.py \
        --model <path-to-table-nano.pth> \
        --dataset "C:\\Users\\<you>\\Videos\\table_tennis_dataset" \
        --conf-threshold 0.3 --output tt_eval.json

Metrics at the fixed confidence threshold (precision/recall and the
ball-detection rate) plus threshold-free AP from the ranked predictions.
The threshold is reported, never tuned on test: select it on valid.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2

VIDEO_SUFFIX_RE = re.compile(r"_\d{3}_\d{5}_t[^_]*$")


def video_prefix(file_name: str) -> str:
    stem = Path(file_name).stem
    return VIDEO_SUFFIX_RE.sub("", stem)


def iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    inter_w = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    inter_h = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = inter_w * inter_h
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def xywh_to_xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def load_model(model_path: Path, meta: dict):
    import rfdetr

    architecture = meta.get("architecture", "RFDETRNano")
    cls = getattr(rfdetr, architecture, None)
    if cls is None or architecture.startswith("RFDETRSeg"):
        raise SystemExit(
            f"unsupported architecture {architecture!r}; expected a detection "
            "class such as RFDETRNano/RFDETRSmall/RFDETRBase from rfdetr 1.11.0"
        )
    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"
    return cls(
        pretrain_weights=str(model_path),
        device=device,
        resolution=int(meta.get("resolution", 560)),
    )


def class_metrics(records, class_name, conf_threshold, iou_threshold):
    """records: per-image dicts with gt/pred boxes for this class."""
    total_gt = sum(len(r["gt"][class_name]) for r in records)
    ranked = []
    for rec in records:
        ranked.extend(rec["preds"][class_name])
    ranked.sort(key=lambda p: p["score"], reverse=True)

    tp_at = fp_at = 0
    cum_tp = cum_fp = 0
    precisions, recalls = [], []
    for pred in ranked:
        if pred["matched"]:
            cum_tp += 1
            if pred["score"] >= conf_threshold:
                tp_at += 1
        else:
            cum_fp += 1
            if pred["score"] >= conf_threshold:
                fp_at += 1
        precisions.append(cum_tp / (cum_tp + cum_fp) if cum_tp + cum_fp else 0.0)
        recalls.append(cum_tp / total_gt if total_gt else 0.0)

    ap = 0.0
    if total_gt and precisions:
        envelope = precisions[:]
        for i in range(len(envelope) - 2, -1, -1):
            envelope[i] = max(envelope[i], envelope[i + 1])
        prev_recall = 0.0
        for precision, recall in zip(envelope, recalls):
            ap += (recall - prev_recall) * precision
            prev_recall = recall

    detected_frames = 0
    gt_frames = 0
    for rec in records:
        if rec["gt"]["ball"]:
            gt_frames += 1
            if any(
                p["matched"] and p["score"] >= conf_threshold
                for p in rec["preds"]["ball"]
            ):
                detected_frames += 1

    return {
        "class": class_name,
        "gt": total_gt,
        "pred_at_threshold": tp_at + fp_at,
        "tp": tp_at,
        "fp": fp_at,
        "fn": total_gt - tp_at,
        "precision": round(tp_at / (tp_at + fp_at), 4) if tp_at + fp_at else 0.0,
        "recall": round(tp_at / total_gt, 4) if total_gt else 0.0,
        "ap": round(ap, 4),
    }, {
        "frames_with_gt_ball": gt_frames,
        "frames_with_ball_detected": detected_frames,
        "rate": round(detected_frames / gt_frames, 4) if gt_frames else 0.0,
    }


def evaluate(model, meta, dataset: Path, split: str, conf_threshold, pred_threshold, iou_threshold, max_images):
    folder = dataset / split
    doc = json.loads((folder / "_annotations.coco.json").read_text(encoding="utf-8"))
    id_to_name = {c["id"]: c["name"] for c in doc["categories"]}
    class_ids = meta.get("class_ids", {"ball": 0, "racket": 1})
    name_by_model_id = {int(v): k for k, v in class_ids.items()}
    gt_by_image = defaultdict(lambda: defaultdict(list))
    for ann in doc["annotations"]:
        name = id_to_name.get(ann["category_id"])
        if name:
            gt_by_image[ann["image_id"]][name].append(xywh_to_xyxy(ann["bbox"]))

    records = []
    missing = []
    selected = doc["images"][:max_images] if max_images else doc["images"]
    for im in selected:
        path = folder / im["file_name"]
        if not path.is_file():
            missing.append(im["file_name"])
            continue
        img = cv2.imread(str(path))
        if img is None:
            missing.append(im["file_name"])
            continue
        detections = model.predict(
            cv2.cvtColor(img, cv2.COLOR_BGR2RGB), threshold=pred_threshold
        )
        preds = defaultdict(list)
        for box, score, class_id in zip(
            detections.xyxy, detections.confidence, detections.class_id
        ):
            name = name_by_model_id.get(int(class_id))
            if name:
                preds[name].append(
                    {"box": [float(v) for v in box], "score": float(score), "matched": False}
                )
        gt = {name: list(gt_by_image[im["id"]].get(name, [])) for name in ("ball", "racket")}
        # Greedy matching per class, highest score first.
        for name in ("ball", "racket"):
            available = list(gt[name])
            for pred in sorted(preds[name], key=lambda p: -p["score"]):
                best, best_iou = None, 0.0
                for cand in available:
                    value = iou(pred["box"], cand)
                    if value > best_iou:
                        best, best_iou = cand, value
                if best is not None and best_iou >= iou_threshold:
                    pred["matched"] = True
                    available.remove(best)
        records.append(
            {
                "file_name": im["file_name"],
                "video": video_prefix(im["file_name"]),
                "gt": gt,
                "preds": {name: preds.get(name, []) for name in ("ball", "racket")},
            }
        )

    def summarise(recs):
        per_class = {}
        ball_rate = None
        for name in ("ball", "racket"):
            metrics, rate = class_metrics(recs, name, conf_threshold, iou_threshold)
            per_class[name] = metrics
            if name == "ball":
                ball_rate = rate
        return {"per_class": per_class, "ball_detection": ball_rate}

    per_video = {}
    by_video = defaultdict(list)
    for rec in records:
        by_video[rec["video"]].append(rec)
    for video, recs in sorted(by_video.items()):
        per_video[video] = {"images": len(recs), **summarise(recs)}

    return {
        "split": split,
        "conf_threshold": conf_threshold,
        "pred_threshold_for_ap": pred_threshold,
        "iou_threshold": iou_threshold,
        "images_evaluated": len(records),
        "missing_images": missing,
        "overall": summarise(records),
        "per_video": per_video,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="trained .pth (sibling .json metadata required)")
    parser.add_argument(
        "--dataset",
        default=str(Path.home() / "Videos" / "table_tennis_dataset"),
    )
    parser.add_argument("--split", choices=["test", "valid"], default="test")
    parser.add_argument("--conf-threshold", type=float, default=0.3)
    parser.add_argument("--pred-threshold", type=float, default=0.05)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--output", default=None, help="optional JSON results file")
    args = parser.parse_args()

    model_path = Path(args.model)
    meta_path = model_path.with_suffix(".json")
    if not model_path.is_file() or not meta_path.is_file():
        raise SystemExit("model .pth and sibling .json metadata must both exist")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model = load_model(model_path, meta)
    result = evaluate(
        model,
        meta,
        Path(args.dataset),
        args.split,
        args.conf_threshold,
        args.pred_threshold,
        args.iou_threshold,
        args.max_images,
    )
    result["model"] = str(model_path)
    result["architecture"] = meta.get("architecture", "RFDETRNano")
    result["resolution"] = meta.get("resolution", 560)

    for name in ("ball", "racket"):
        m = result["overall"]["per_class"][name]
        print(
            f"{name}: AP={m['ap']:.4f} precision={m['precision']:.4f} "
            f"recall={m['recall']:.4f} (gt={m['gt']} tp={m['tp']} fp={m['fp']} fn={m['fn']})"
        )
    rate = result["overall"]["ball_detection"]
    print(
        f"ball frames detected: {rate['frames_with_ball_detected']}/"
        f"{rate['frames_with_gt_ball']} = {rate['rate']:.4f}"
    )
    for video, data in sorted(result["per_video"].items()):
        ball = data["per_class"]["ball"]
        racket = data["per_class"]["racket"]
        vrate = data["ball_detection"]
        print(
            f"{video}: images={data['images']} ball AP={ball['ap']:.4f} "
            f"P={ball['precision']:.4f} R={ball['recall']:.4f} | "
            f"racket AP={racket['ap']:.4f} P={racket['precision']:.4f} R={racket['recall']:.4f} | "
            f"ball-detected {vrate['frames_with_ball_detected']}/{vrate['frames_with_gt_ball']}"
        )
    if args.output:
        Path(args.output).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("wrote", args.output)


if __name__ == "__main__":
    main()
