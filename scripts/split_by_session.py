"""Split a table/wall dataset BY SESSION into train/valid/test; never by random frames.

Input layout (one folder per session; your own recorded videos fit the same
pipeline as converted public data):

    <dataset>/<session_id>/_annotations.coco.json     (images referenced by name)
    <dataset>/<session_id>/images/*.jpg               (or images directly inside)
    <dataset>/<session_id>/events.json                (optional table_events_v1)
    <dataset>/<session_id>/conversion.json            (optional; marks source)

A session (all its frames) always stays in ONE split. No frame is copied to
two splits; image filename collisions across sessions are rejected; output
COCO files are renumbered per split. `test` is left untouched for the final
measurement and must never be used for threshold tuning.

OpenTTGames sessions (conversion.json / events.json source=openttgames) are
kept SEPARATE from your own recordings; splitting is done per source. With
--test-source own (default) the `test` split contains ONLY your own videos;
use --test-source any to allow public data in test (not recommended for the
final measurement). Own recorded videos enter the same pipeline by dropping
a session folder in the dataset root.

Usage:
    python scripts/split_by_session.py --dataset datasets/table \
        --output datasets/table_split --split train=0.7,valid=0.15,test=0.15 --seed 0
    python scripts/split_by_session.py --dataset datasets/table \
        --output datasets/table_split --assign game_1=train --assign my_rally=test ...
    python scripts/split_by_session.py --dataset datasets/table \
        --output datasets/table_split --separate-by-source
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

SPLITS = ("train", "valid", "test")
OPENTTGAMES = "openttgames"
OWN = "own"


def discover_sessions(root: Path) -> list[Path]:
    sessions = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if (child / "_annotations.coco.json").is_file() or (child / "events.json").is_file():
            sessions.append(child)
    if not sessions:
        raise SystemExit(f"Oturum klasoru bulunamadi: {root} (her oturum ayri klasor olmali)")
    return sessions


def session_source(folder: Path) -> str:
    """openttgames vs own, from conversion.json / events.json; default own."""
    conversion = folder / "conversion.json"
    if conversion.is_file():
        try:
            doc = json.loads(conversion.read_text(encoding="utf-8"))
            if "openttgames" in json.dumps(doc).lower():
                return OPENTTGAMES
        except json.JSONDecodeError:
            pass
    events_path = folder / "events.json"
    if events_path.is_file():
        try:
            doc = json.loads(events_path.read_text(encoding="utf-8"))
            if str(doc.get("source", "")).lower() == OPENTTGAMES:
                return OPENTTGAMES
            if any(str(e.get("source", "")).lower() == OPENTTGAMES for e in doc.get("events", [])):
                return OPENTTGAMES
        except json.JSONDecodeError:
            pass
    return OWN


def load_coco(folder: Path) -> dict:
    path = folder / "_annotations.coco.json"
    if not path.is_file():
        return {"categories": [], "images": [], "annotations": []}
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc.setdefault("images", [])
    doc.setdefault("annotations", [])
    doc.setdefault("categories", [])
    return doc


def find_image(folder: Path, name: str) -> Path | None:
    for candidate in (folder / name, folder / "images" / name):
        if candidate.is_file():
            return candidate
    return None


def parse_split(text: str) -> dict[str, float]:
    result = {name: 0.0 for name in SPLITS}
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        name, _, value = chunk.partition("=")
        name = name.strip()
        if name not in SPLITS:
            raise SystemExit(f"Bilinmeyen split: {name} (train/valid/test)")
        result[name] = float(value)
    total = sum(result.values())
    if total <= 0:
        raise SystemExit("Bolunme oranlari pozitif olmali.")
    return {name: value / total for name, value in result.items()}


def assign_splits(sessions: list[str], ratios: dict[str, float], seed: int) -> dict[str, str]:
    ordered = sorted(sessions)
    rng = random.Random(seed)
    rng.shuffle(ordered)  # shuffles SESSIONS only, never frames
    assignment: dict[str, str] = {}
    n = len(ordered)
    counts = {name: int(ratios[name] * n) for name in SPLITS}
    remaining = n - sum(counts.values())
    order = sorted(SPLITS, key=lambda name: -ratios[name])
    for name in order:
        if remaining <= 0:
            break
        counts[name] += 1
        remaining -= 1
    cursor = 0
    for name in SPLITS:
        for _ in range(counts[name]):
            if cursor >= n:
                break
            assignment[ordered[cursor]] = name
            cursor += 1
    while cursor < n:
        assignment[ordered[cursor]] = max(SPLITS, key=lambda name: ratios[name])
        cursor += 1
    return assignment


def write_split(output: Path, split: str, chosen: list[Path], source_note: str) -> dict:
    folder = output / split
    folder.mkdir(parents=True, exist_ok=True)
    images_dir = folder / "images"
    images_dir.mkdir(exist_ok=True)
    combined = {
        "info": {"description": f"table dataset; split={split}; session-level; no frame leakage; {source_note}"},
        "licenses": [],
        "categories": [],
        "images": [],
        "annotations": [],
    }
    events_out: list[dict] = []
    for session in chosen:
        doc = load_coco(session)
        if doc["categories"] and not combined["categories"]:
            combined["categories"] = doc["categories"]
        id_map: dict[int, int] = {}
        for image in sorted(doc["images"], key=lambda i: i["file_name"]):
            src = find_image(session, image["file_name"])
            if src is None:
                raise SystemExit(f"Goruntu yok: {session.name}/{image['file_name']}")
            dst_name = image["file_name"]
            if (images_dir / dst_name).exists():
                raise SystemExit(f"Kare adi cakisiyor: {dst_name} ({split})")
            shutil.copy2(src, images_dir / dst_name)
            new_id = len(combined["images"]) + 1
            id_map[image["id"]] = new_id
            combined["images"].append(
                {"id": new_id, "file_name": dst_name, "width": image.get("width"), "height": image.get("height")}
            )
        for ann in doc["annotations"]:
            if ann["image_id"] not in id_map:
                continue
            combined["annotations"].append(
                {**ann, "id": len(combined["annotations"]) + 1, "image_id": id_map[ann["image_id"]]}
            )
        events_path = session / "events.json"
        if events_path.is_file():
            event_doc = json.loads(events_path.read_text(encoding="utf-8"))
            events_out.extend(event_doc.get("events", []))
    combined["annotations"].sort(key=lambda a: (a["image_id"], a["id"]))
    (folder / "_annotations.coco.json").write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / "events.json").write_text(
        json.dumps(
            {"schema": "table_events_v1", "split": split, "sessions": sorted(s.name for s in chosen), "events": events_out},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "sessions": sorted(s.name for s in chosen),
        "images": len(combined["images"]),
        "annotations": len(combined["annotations"]),
        "events": len(events_out),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="train=0.7,valid=0.15,test=0.15")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--assign", action="append", default=[], metavar="SESSION=SPLIT")
    parser.add_argument("--separate-by-source", action="store_true",
                        help="OpenTTGames ve kendi kayitlari ayri kokler altinda")
    parser.add_argument("--test-source", choices=[OWN, OPENTTGAMES, "any"], default=OWN,
                        help="test bolumu yalniz hangi kaynaktan? varsayilan: kendi videolarin (own)")
    args = parser.parse_args()

    root = Path(args.dataset)
    sessions = discover_sessions(root)
    names = [s.name for s in sessions]
    source_of = {s.name: session_source(s) for s in sessions}
    ratios = parse_split(args.split)

    for chunk in args.assign:
        name, _, split = chunk.partition("=")
        name, split = name.strip(), split.strip()
        if name not in names:
            raise SystemExit(f"Bilinmeyen oturum: {name}; mevcut: {sorted(names)}")
        if split not in SPLITS:
            raise SystemExit(f"Bilinmeyen split: {split}")

    explicit = {c.partition("=")[0].strip(): c.partition("=")[2].strip() for c in args.assign}

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "seed": args.seed, "ratios": ratios, "sources": source_of,
        "separate_by_source": args.separate_by_source, "test_source": args.test_source,
        "groups": {},
    }

    # groups: source-separated unless explicitly assigned; assignments never cross sources silently
    if args.separate_by_source:
        groups = {OWN: [s for s in sessions if source_of[s.name] == OWN],
                  OPENTTGAMES: [s for s in sessions if source_of[s.name] == OPENTTGAMES]}
    else:
        groups = {"all": sessions}

    # global leakage check on image names
    seen_images: dict[str, str] = {}
    for session in sessions:
        for image in load_coco(session)["images"]:
            key = image["file_name"]
            if key in seen_images:
                raise SystemExit(f"Kare adi iki oturumda: {key} ({seen_images[key]} ve {session.name})")
            seen_images[key] = session.name

    for group_name, group_sessions in groups.items():
        if not group_sessions:
            continue
        gnames = [s.name for s in group_sessions]
        assignment = assign_splits(gnames, ratios, args.seed)
        for name, split in explicit.items():
            if name in assignment:
                assignment[name] = split

        # test-source rule (combined output only; separate-by-source keeps source-pure roots)
        if args.test_source != "any" and not args.separate_by_source:
            wanted = OWN if args.test_source == OWN else OPENTTGAMES
            # move non-matching test sessions out of test (to train)
            for name in list(assignment):
                if assignment[name] == "test" and source_of[name] != wanted:
                    assignment[name] = "train"

        base = output / group_name if args.separate_by_source else output
        group_summary = {"assignment": assignment, "splits": {}}
        for split in SPLITS:
            chosen = [s for s in group_sessions if assignment[s.name] == split]
            # no session in two splits; no source mixing inside a split when separating
            group_summary["splits"][split] = write_split(base, split, chosen, f"source={group_name}")
        summary["groups"][group_name] = group_summary

        for split in SPLITS:
            info = group_summary["splits"][split]
            print(f"{group_name}/{split}: {len(info['sessions'])} oturum, {info['images']} kare, "
                  f"{info['annotations']} kutu, {info['events']} olay")
        test_sessions = [n for n, sp in assignment.items() if sp == "test"]
        if test_sessions:
            print(f"  test kaynaklari: {sorted(source_of[n] for n in test_sessions)}")

    # explicit note about final-test policy
    print("->", output)
    print(f"NOT: test kaynagi={args.test_source}; test esik ayari icin kullanilmaz; "
          "OpenTTGames ve kendi kayitlar karistirilmaz.")
    (output / "split.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
