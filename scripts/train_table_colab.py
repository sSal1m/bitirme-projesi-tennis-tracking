"""Fine-tune RF-DETR Nano for table tennis on Google Colab (GPU).

Paste/run in Colab (Runtime -> T4 GPU). Nothing here runs on CPU; a CUDA
device is required. NO accuracy is claimed: measure afterwards with
scripts/evaluate_table.py on a held-out, session-split, reviewed test set
that was NEVER used for tuning.

    !pip install rfdetr==1.11.0 'rfdetr[train,loggers]'
    !python scripts/train_table_colab.py --dataset datasets/table_split \
        --output /content/runs/table-nano --epochs 40 --batch-size 2

Dataset layout (session-level split, see scripts/split_by_session.py):

    <dataset>/train/_annotations.coco.json + images/*.jpg
    <dataset>/valid/_annotations.coco.json + images/*.jpg
    <dataset>/test/_annotations.coco.json + images/*.jpg   (never tune on test)

Classes: default 'ball,racket' (table-tennis table mode). If your dataset
has no racket boxes (e.g. OpenTTGames-only + no own racket labelling),
train with --classes ball AND keep the pose-wrist + ball-turn contact
fallback (contact_source=pose_wrist_turn); table mode works without a
racket model. Racket boxes only ever come from your own videos.

Outputs (best weights + hash + summary):
    <output>/table-nano.pth        (copy of checkpoint_best_total.pth)
    <output>/table-nano.json       (architecture, classes, resolution, sha256, ...)
    <output>/training_summary.json (args, versions, dataset counts, sha256)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

RFDETR_VERSION = "1.11.0"
RESOLUTION = 576


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_dataset(root: Path, classes: list[str], splits=("train", "valid")) -> dict:
    counts: dict[str, dict] = {}
    seen_sessions: dict[str, str] = {}
    for split in splits:
        folder = root / split
        coco = folder / "_annotations.coco.json"
        if not coco.is_file():
            raise SystemExit(f"Bolum yok: {coco}")
        doc = json.loads(coco.read_text(encoding="utf-8"))
        names = {c["name"] for c in doc.get("categories", [])}
        missing = [c for c in classes if c not in names]
        if missing:
            raise SystemExit(f"{split}: eksik siniflar {missing}; mevcut {sorted(names)}")
        images = doc.get("images", [])
        annotations = doc.get("annotations", [])
        if not images:
            raise SystemExit(f"{split}: bos bolum.")
        ids = {i["id"] for i in images}
        for image in images:
            if not (folder / "images" / image["file_name"]).is_file() and not (folder / image["file_name"]).is_file():
                raise SystemExit(f"Kare eksik: {split}/{image['file_name']}")
        for ann in annotations:
            if ann["image_id"] not in ids:
                raise SystemExit(f"{split}: gecersiz image_id referansi.")
            if ann.get("category_id") is None or ann["category_id"] < 0:
                raise SystemExit(f"{split}: gecersiz category_id.")
            if len(ann.get("bbox", [])) != 4 or min(ann["bbox"][2:]) <= 0:
                raise SystemExit(f"{split}: gecersiz COCO kutusu.")
        # session-level leakage: recording key = filename prefix before first '_'
        for image in images:
            k = image["file_name"].split("_", 1)[0]
            if k in seen_sessions and seen_sessions[k] != split:
                raise SystemExit(f"Oturum iki bolumde: {k}")
            seen_sessions[k] = split
        counts[split] = {"images": len(images), "annotations": len(annotations)}
    # test split, if present, must not share sessions
    test_coco = root / "test" / "_annotations.coco.json"
    if test_coco.is_file():
        doc = json.loads(test_coco.read_text(encoding="utf-8"))
        for image in doc.get("images", []):
            k = image["file_name"].split("_", 1)[0]
            if k in seen_sessions and seen_sessions[k] != "test":
                raise SystemExit(f"Oturum iki bolumde (test sizintisi): {k}")
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--resolution", type=int, default=RESOLUTION)
    parser.add_argument("--classes", default="ball,racket", help="Virgulle: ball,racket veya ball")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    if not classes:
        raise SystemExit("En az bir sinif gerekli.")
    root = Path(args.dataset)
    counts = validate_dataset(root, classes)
    if args.check_only:
        print("COCO yapisi ve oturum bazli bolum ayrimi uygun:", counts)
        return 0

    try:
        import torch
    except ImportError as exc:
        raise SystemExit("torch gerekli (Colab GPU).") from exc
    if not torch.cuda.is_available():
        raise SystemExit("Egitim icin CUDA GPU gerekli. Runtime -> T4 GPU sec.")

    try:
        from rfdetr import RFDETRNano
    except ImportError as exc:
        raise SystemExit(f"rfdetr=={RFDETR_VERSION} kurulu degil; pip install rfdetr[train,loggers].") from exc

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model = RFDETRNano(resolution=args.resolution)
    model.train(
        dataset_dir=str(root),
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        output_dir=str(output),
        resolution=args.resolution,
        device="cuda",
        early_stopping=True,
        early_stopping_patience=8,
        tensorboard=False,
        wandb=False,
    )

    best = output / "checkpoint_best_total.pth"
    if not best.is_file():
        candidates = sorted(output.glob("*.pth"))
        if not candidates:
            raise SystemExit("Hicbir .pth checkpoint uretilmedi.")
        best = candidates[-1]
        print("checkpoint_best_total.pth yok; yedek:", best.name)

    bundle = output / "table-nano.pth"
    shutil.copy2(best, bundle)
    class_ids = {name: index for index, name in enumerate(classes)}
    metadata = {
        "architecture": "RFDETRNano",
        "resolution": args.resolution,
        "class_ids": class_ids,
        "rfdetr_version": RFDETR_VERSION,
        "sha256": sha256(bundle),
        "dataset": str(root),
        "epochs": args.epochs,
        "mode": "table_tennis",
        "validation": "Olcum scripts/evaluate_table.py ile; test oturumu esik ayari icin kullanilmaz.",
    }
    (output / "table-nano.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "script": "scripts/train_table_colab.py",
        "args": vars(args),
        "classes": classes,
        "dataset_counts": counts,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.cuda.get_device_name(0),
        "rfdetr_version": RFDETR_VERSION,
        "best_source": best.name,
        "table_nano_pth": str(bundle),
        "sha256": metadata["sha256"],
        "note": "Egitim kaybi saha dogrulugu degildir; bagimsiz incelenmis test referansi gerekir.",
    }
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Model paketi: {bundle} + {output / 'table-nano.json'}")
    print(f"Ozet: {output / 'training_summary.json'}  sha256={metadata['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
