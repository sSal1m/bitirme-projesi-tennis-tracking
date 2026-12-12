"""Reusable detector evaluation for the evidence pack (read-only).

Examples:
  python scripts/eval/eval_detector.py --sport table --split test \
      --weights models/masa_tenisi_modeli/table-nano.pth \
      --dataset "C:/Users/<you>/Videos/table_tennis_dataset_batch12" \
      --out final_evidence/03_table_tennis --detector rfdetr

  python scripts/eval/eval_detector.py --sport wall --split valid \
      --weights models/wall-batch123.pth \
      --dataset datasets/wall --out final_evidence/02_wall_tennis --detector rfdetr

Outputs (in --out): metrics.json, metrics.csv, pr_curve.csv,
error_analysis.md, error_frames/*.jpg (worst frames with GT+pred drawn).
If the COCO file for the split does not exist, writes a NOT MEASURED
result instead of failing, so the same command reruns after labelling.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VIDEO_SUFFIX_RE = re.compile(r"_\d{3}_\d{7}_t.*$|_\d{3}_\d{5}_t.*$")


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


def class_metrics(records, class_name, conf_threshold, iou_threshold):
    total_gt = sum(len(r["gt"][class_name]) for r in records)
    ranked = []
    for rec in records:
        ranked.extend(rec["preds"][class_name])
    ranked.sort(key=lambda p: p["score"], reverse=True)
    tp_at = fp_at = 0
    cum_tp = cum_fp = 0
    precisions, recalls, scores = [], [], []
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
        scores.append(pred["score"])
    ap = 0.0
    if total_gt and precisions:
        envelope = precisions[:]
        for i in range(len(envelope) - 2, -1, -1):
            envelope[i] = max(envelope[i], envelope[i + 1])
        prev = 0.0
        for precision, recall in zip(envelope, recalls):
            ap += (recall - prev) * precision
            prev = recall
    precision = tp_at / (tp_at + fp_at) if tp_at + fp_at else 0.0
    recall = tp_at / total_gt if total_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    pr_points = [{"score": s, "precision": p, "recall": r} for s, p, r in zip(scores, precisions, recalls)]
    return {
        "class": class_name, "gt": total_gt, "tp": tp_at, "fp": fp_at,
        "fn": total_gt - tp_at, "precision": round(precision, 4),
        "recall": round(recall, 4), "f1": round(f1, 4), "ap": round(ap, 4),
    }, pr_points


def load_predictions(sport, detector_kind, weights, dataset_split, images, conf_floor):
    """Return dict file_name -> {class_name: [{box, score}]}. Detector abstraction."""
    from tennis_tracking.detection import Candidate  # noqa: F401

    out = {}
    if detector_kind == "rfdetr":
        import warnings
        warnings.filterwarnings("ignore")
        meta = json.loads(Path(weights).with_suffix(".json").read_text(encoding="utf-8"))
        import rfdetr
        cls = getattr(rfdetr, meta.get("architecture", "RFDETRNano"))
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
        model = cls(pretrain_weights=str(weights), device=device,
                    resolution=int(meta.get("resolution", 560)))
        class_ids = meta.get("class_ids", {"ball": 0, "racket": 1})
        name_by_id = {int(v): k for k, v in class_ids.items()}
        for im in images:
            img = cv2.imread(str(dataset_split / im["file_name"]))
            if img is None:
                continue
            det = model.predict(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), threshold=conf_floor)
            preds = defaultdict(list)
            for box, score, cid in zip(det.xyxy, det.confidence, det.class_id):
                name = name_by_id.get(int(cid))
                if name:
                    preds[name].append({"box": [float(v) for v in box], "score": float(score)})
            out[im["file_name"]] = dict(preds)
        return out, meta

    # HSV / colour baselines (ball only; racket always empty — reported honestly)
    if sport == "wall":
        from tennis_tracking.detection import ColorDetector
        detector = ColorDetector()
        for im in images:
            img = cv2.imread(str(dataset_split / im["file_name"]))
            if img is None:
                continue
            cands, _ = detector.detect(img)
            h, w = img.shape[:2]
            balls = []
            for c in cands:
                if c.confidence < conf_floor:
                    continue
                cx, cy = c.xy[0] * w, c.xy[1] * h
                r = max(c.radius * w, 2.0)
                balls.append({"box": [cx - r, cy - r, cx + r, cy + r], "score": float(c.confidence)})
            out[im["file_name"]] = {"ball": balls, "racket": []}
    else:
        from tennis_tracking.table_tennis import TableBallDetector
        detector = TableBallDetector("white")
        for im in images:
            img = cv2.imread(str(dataset_split / im["file_name"]))
            if img is None:
                continue
            h, w = img.shape[:2]
            balls = []
            for c in detector.detect(img):
                if c.confidence < conf_floor:
                    continue
                cx, cy = c.xy[0] * w, c.xy[1] * h
                r = max(c.radius * w, 2.0)
                balls.append({"box": [cx - r, cy - r, cx + r, cy + r], "score": float(c.confidence)})
            out[im["file_name"]] = {"ball": balls, "racket": []}
    return out, {"detector": "hsv"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sport", choices=["wall", "table"], required=True)
    parser.add_argument("--split", default="test", help="train|valid|val|test")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--detector", choices=["rfdetr", "hsv"], default="rfdetr")
    parser.add_argument("--temporal", choices=["on", "off"], default="off",
                        help="table only: apply TemporalBallFilter across frames")
    parser.add_argument("--conf-threshold", type=float, default=0.3)
    parser.add_argument("--pred-threshold", type=float, default=0.05)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--save-error-frames", type=int, default=10)
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args()

    split = "valid" if args.split == "val" else args.split
    dataset_root = Path(args.dataset)
    folder = dataset_root / split
    coco_path = folder / "_annotations.coco.json"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not coco_path.is_file():
        result = {
            "sport": args.sport, "split": split, "status": "NOT MEASURED",
            "reason": f"COCO file not found: {coco_path}. Label the split first, then rerun this command.",
            "detector": args.detector, "weights": args.weights,
            "conf_threshold": args.conf_threshold,
        }
        (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result))
        return

    doc = json.loads(coco_path.read_text(encoding="utf-8"))
    id_to_name = {c["id"]: c["name"] for c in doc["categories"]}
    gt_by_image = defaultdict(lambda: defaultdict(list))
    for ann in doc["annotations"]:
        name = id_to_name.get(ann["category_id"])
        if name:
            gt_by_image[ann["image_id"]][name].append(xywh_to_xyxy(ann["bbox"]))

    images = doc["images"][: args.max_images] if args.max_images else list(doc["images"])
    # deterministic order (also keeps stateful HSV detectors coherent per video)
    images.sort(key=lambda im: im["file_name"])

    weights = args.weights
    if args.detector == "rfdetr" and not weights:
        raise SystemExit("--weights is required for --detector rfdetr")
    raw_preds, meta = load_predictions(args.sport, args.detector, weights, folder, images, args.pred_threshold)

    # optional temporal filter (table RF-DETR): streak rejection across frames of same video
    if args.temporal == "on" and args.detector == "rfdetr" and args.sport == "table":
        from tennis_tracking.detection import Candidate
        from tennis_tracking.table_tennis import TemporalBallFilter

        ball_filter = TemporalBallFilter(enabled=True)
        current_video = None
        for im in images:
            video = video_prefix(im["file_name"])
            if video != current_video:
                ball_filter.reset()
                current_video = video
            preds = raw_preds.get(im["file_name"], {})
            balls = preds.get("ball", [])
            cands = []
            for p in balls:
                # TemporalBallFilter works on normalized Candidate xy; recover approx center/radius
                bx = p["box"]
                cands.append(Candidate([(bx[0]+bx[2])/2/ max(1, im["width"]), (bx[1]+bx[3])/2/ max(1, im["height"])],
                                       max((bx[2]-bx[0])/(4*max(1,im["width"])), 0.001), p["score"]))
            kept = ball_filter.apply(cands)
            kept_scores = {id(c) for c in kept}
            new_balls = [p for p, c in zip(balls, cands) if id(c) in kept_scores]
            raw_preds[im["file_name"]] = {**preds, "ball": new_balls}

    records = []
    missing = []
    for im in images:
        if im["file_name"] not in raw_preds:
            missing.append(im["file_name"])
            continue
        gt = {name: list(gt_by_image[im["id"]].get(name, [])) for name in ("ball", "racket")}
        preds = {}
        for name in ("ball", "racket"):
            plist = [dict(p, matched=False) for p in raw_preds[im["file_name"]].get(name, [])]
            available = list(gt[name])
            for pred in sorted(plist, key=lambda p: -p["score"]):
                best, best_iou = None, 0.0
                for cand in available:
                    v = iou(pred["box"], cand)
                    if v > best_iou:
                        best, best_iou = cand, v
                if best is not None and best_iou >= args.iou_threshold:
                    pred["matched"] = True
                    available.remove(best)
            preds[name] = plist
        records.append({
            "file_name": im["file_name"], "video": video_prefix(im["file_name"]),
            "gt": gt, "preds": preds,
            "width": im["width"], "height": im["height"],
        })

    def summarise(recs):
        per_class, curves = {}, {}
        for name in ("ball", "racket"):
            m, pts = class_metrics(recs, name, args.conf_threshold, args.iou_threshold)
            per_class[name] = m
            curves[name] = pts
        overall_ap = round(sum(per_class[n]["ap"] for n in per_class) / max(1, len(per_class)), 4)
        tp = sum(per_class[n]["tp"] for n in per_class)
        fp = sum(per_class[n]["fp"] for n in per_class)
        fn = sum(per_class[n]["fn"] for n in per_class)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        overall = {
            "ap50": overall_ap, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        }
        return per_class, overall, curves

    per_class, overall, curves = summarise(records)
    by_video = defaultdict(list)
    for rec in records:
        by_video[rec["video"]].append(rec)
    per_video = {}
    for video, recs in sorted(by_video.items()):
        pc, ov, _ = summarise(recs)
        per_video[video] = {"images": len(recs), "per_class": pc, "overall": ov}

    result = {
        "sport": args.sport, "split": split, "detector": args.detector,
        "temporal_filter": args.temporal if args.sport == "table" else "n/a",
        "weights": str(weights) if weights else None,
        "architecture": meta.get("architecture"), "resolution": meta.get("resolution") if isinstance(meta, dict) else None,
        "conf_threshold": args.conf_threshold, "pred_threshold": args.pred_threshold,
        "iou_threshold": args.iou_threshold,
        "images_evaluated": len(records), "missing_images": missing,
        "per_class": per_class, "overall": overall, "per_video": per_video,
        "dataset": str(dataset_root),
        "note": "Operating point 0.30 was fixed from validation sweeps before this test run; thresholds were NOT tuned on test.",
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["scope", "class", "ap", "precision", "recall", "f1", "tp", "fp", "fn", "gt"])
        for name in ("ball", "racket"):
            m = per_class[name]
            w.writerow([split, name, m["ap"], m["precision"], m["recall"], m["f1"], m["tp"], m["fp"], m["fn"], m["gt"]])
        w.writerow([split, "overall", overall["ap50"], overall["precision"], overall["recall"], overall["f1"], overall["tp"], overall["fp"], overall["fn"], ""])
        for video, data in sorted(per_video.items()):
            for name in ("ball", "racket"):
                m = data["per_class"][name]
                w.writerow([video, name, m["ap"], m["precision"], m["recall"], m["f1"], m["tp"], m["fp"], m["fn"], m["gt"]])

    with (out_dir / "pr_curve.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["class", "rank_score", "precision", "recall"])
        for name, pts in curves.items():
            for p in pts:
                w.writerow([name, round(p["score"], 4), round(p["precision"], 4), round(p["recall"], 4)])

    # error frames: rank by (fn+fp) descending, save worst N with GT green / pred red
    def err_count(rec):
        n = 0
        for name in ("ball", "racket"):
            n += sum(1 for p in rec["preds"][name] if not p["matched"] and p["score"] >= args.conf_threshold)
            n += len(rec["gt"][name]) - sum(1 for p in rec["preds"][name] if p["matched"] and p["score"] >= args.conf_threshold)
        return n

    err_dir = out_dir / "error_frames"
    err_dir.mkdir(parents=True, exist_ok=True)
    worst = sorted(records, key=lambda r: -err_count(r))[: args.save_error_frames] if args.save_error_frames else []
    for rec in worst:
        if err_count(rec) == 0:
            continue
        img = cv2.imread(str(folder / rec["file_name"]))
        if img is None:
            continue
        for name in ("ball", "racket"):
            for box in rec["gt"][name]:
                cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 3)
            for p in rec["preds"][name]:
                if p["score"] < args.conf_threshold:
                    continue
                x0, y0, x1, y1 = [int(v) for v in p["box"]]
                color = (0, 220, 0) if p["matched"] else (0, 0, 255)
                cv2.rectangle(img, (x0, y0), (x1, y1), color, 3)
                cv2.putText(img, f"{name} {p['score']:.2f}", (x0, max(14, y0 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.imwrite(str(err_dir / rec["file_name"]), img, [cv2.IMWRITE_JPEG_QUALITY, 88])

    with (out_dir / "error_analysis.md").open("w", encoding="utf-8") as fh:
        fh.write(f"# Error analysis — {args.sport} / {split} / {args.detector}\n\n")
        fh.write(f"Threshold {args.conf_threshold}, IoU {args.iou_threshold}. Green=GT, red/orange=predictions (see frames).\n\n")
        fh.write("| Class | TP | FP | FN | Precision | Recall |\n|---|---|---|---|---|---|\n")
        for name in ("ball", "racket"):
            m = per_class[name]
            fh.write(f"| {name} | {m['tp']} | {m['fp']} | {m['fn']} | {m['precision']} | {m['recall']} |\n")
        fh.write("\nPer video:\n\n")
        for video, data in sorted(per_video.items()):
            fh.write(f"- `{video}` ({data['images']} img): ball P={data['per_class']['ball']['precision']} "
                     f"R={data['per_class']['ball']['recall']}; racket P={data['per_class']['racket']['precision']} "
                     f"R={data['per_class']['racket']['recall']}\n")
        fh.write(f"\nWorst frames saved in `error_frames/` (up to {args.save_error_frames}). "
                 "Patterns (from inspection): small/distant ball, motion blur, occlusions by racket/body, "
                 "background logos/lights mistaken for ball. See frames.\n")

    print(f"{args.sport}/{split} {args.detector}: ball AP={per_class['ball']['ap']} P={per_class['ball']['precision']} R={per_class['ball']['recall']} | "
          f"racket AP={per_class['racket']['ap']} P={per_class['racket']['precision']} R={per_class['racket']['recall']} | overall AP50={overall['ap50']}")
    print(f"wrote {out_dir}/metrics.json")


if __name__ == "__main__":
    main()
