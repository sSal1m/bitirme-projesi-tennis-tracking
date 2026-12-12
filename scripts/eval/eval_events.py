"""Wall-tennis contact-event evaluation (evidence pack, read-only).

Inputs (CSV with header):
  video,time_s,event,shot_type,wall_x,wall_y
  event in {racket, wall}; shot_type in {FH, BH, unknown} (racket rows).

Computes, per contact type and overall:
  - contact-detection F1 with tolerance (default +/-0.08 s), greedy match
  - FH/BH accuracy and coverage on matched racket contacts
  - normalized mean wall-position error (matched wall contacts with positions)
    and wall-position coverage

Usage:
  python scripts/eval/eval_events.py --reference ref.csv --predicted pred.csv [--tolerance 0.08] [--out result.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def read_events(path: Path):
    events = []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if not row.get("time_s"):
                continue
            def _f(key):
                v = row.get(key)
                if v in (None, "", "-"):
                    return None
                try:
                    return float(v)
                except ValueError:
                    return None
            events.append({
                "video": (row.get("video") or "").strip(),
                "time_s": float(row["time_s"]),
                "event": (row.get("event") or "").strip().lower(),
                "shot_type": (row.get("shot_type") or "unknown").strip().upper(),
                "wall_x": _f("wall_x"), "wall_y": _f("wall_y"),
            })
    return events


def match_group(actual, predicted, tolerance):
    used = set()
    pairs = []
    for a in actual:
        best_i, best_d = None, None
        for i, p in enumerate(predicted):
            if i in used or p["video"] != a["video"]:
                continue
            d = abs(p["time_s"] - a["time_s"])
            if d <= tolerance and (best_d is None or d < best_d):
                best_i, best_d = i, d
        if best_i is not None:
            used.add(best_i)
            pairs.append((a, predicted[best_i]))
    tp = len(pairs)
    fp = len(predicted) - tp
    fn = len(actual) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return pairs, {"tp": tp, "fp": fp, "fn": fn,
                   "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def evaluate(reference, predicted, tolerance):
    result = {"tolerance_s": tolerance, "overall": None, "racket": None, "wall": None,
              "fhbh": {}, "wall_position": {}}
    all_pairs, overall = match_group(reference, predicted, tolerance)
    result["overall"] = overall
    for kind in ("racket", "wall"):
        pairs, m = match_group([e for e in reference if e["event"] == kind],
                               [e for e in predicted if e["event"] == kind], tolerance)
        result[kind] = m
        if kind == "racket":
            classified = [(a, p) for a, p in pairs if a["shot_type"] in ("FH", "BH") and p["shot_type"] in ("FH", "BH")]
            correct = sum(1 for a, p in classified if a["shot_type"] == p["shot_type"])
            result["fhbh"] = {
                "matched_racket": len(pairs),
                "classified_both": len(classified),
                "correct": correct,
                "accuracy_on_classified": round(correct / len(classified), 4) if classified else None,
                "coverage": round(len(classified) / len(pairs), 4) if pairs else None,
            }
        else:
            errs = []
            for a, p in pairs:
                if None not in (a["wall_x"], a["wall_y"], p["wall_x"], p["wall_y"]):
                    errs.append(math.hypot(a["wall_x"] - p["wall_x"], a["wall_y"] - p["wall_y"]))
            result["wall_position"] = {
                "matched_with_position": len(errs),
                "mean_normalized_error": round(sum(errs) / len(errs), 4) if errs else None,
                "coverage": round(len(errs) / len(pairs), 4) if pairs else None,
            }
    return result


def synthetic_sanity():
    """Tiny synthetic check (NOT a result): proves matching arithmetic."""
    ref = [{"video": "v", "time_s": 1.00, "event": "racket", "shot_type": "FH", "wall_x": None, "wall_y": None},
           {"video": "v", "time_s": 1.50, "event": "wall", "shot_type": "unknown", "wall_x": 0.5, "wall_y": 0.5}]
    pred = [{"video": "v", "time_s": 1.05, "event": "racket", "shot_type": "FH", "wall_x": None, "wall_y": None},
            {"video": "v", "time_s": 1.62, "event": "wall", "shot_type": "unknown", "wall_x": 0.6, "wall_y": 0.4}]
    return evaluate(ref, pred, 0.08)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default=None)
    parser.add_argument("--predicted", default=None)
    parser.add_argument("--tolerance", type=float, default=0.08)
    parser.add_argument("--out", default=None)
    parser.add_argument("--synthetic", action="store_true", help="run the tiny synthetic sanity check only")
    args = parser.parse_args()

    if args.synthetic or not args.reference:
        res = synthetic_sanity()
        res["synthetic"] = True
        res["note"] = "SYNTHETIC SANITY CHECK ONLY - not a measured result."
        print(json.dumps(res, indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return
    if not args.predicted:
        parser.error("--predicted is required with --reference (or use --synthetic)")
    ref = read_events(Path(args.reference))
    pred = read_events(Path(args.predicted))
    res = evaluate(ref, pred, args.tolerance)
    res["reference"] = str(args.reference)
    res["predicted"] = str(args.predicted)
    res["reference_events"] = len(ref)
    res["predicted_events"] = len(pred)
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
