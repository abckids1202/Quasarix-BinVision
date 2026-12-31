"""BinVision Phase 1: strict TACO download, preparation, training and export.

Python 3.11+. No frontend. Run --help for commands.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import random
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import requests
import yaml

SEED = 42


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_path(root, name):
    root = Path(root).resolve()
    p = (root / name).resolve()
    if not p.is_relative_to(root):
        raise ValueError(f"Path escapes dataset: {name}")
    return p


def load_coco(annotations):
    d = json.loads(Path(annotations).read_text(encoding="utf-8"))
    for key in ("images", "annotations", "categories"):
        if key not in d or not d[key]:
            raise ValueError(f"Missing or empty COCO field: {key}")
        ids = [r["id"] for r in d[key]]
        if key != "annotations" and len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate IDs in {key}")
    names = [i["file_name"] for i in d["images"]]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate image filenames")
    duplicates = {k: v for k, v in Counter(a["id"] for a in d["annotations"]).items() if v > 1}
    d["annotation_id_policy"] = {"duplicate_source_ids": duplicates,
                                 "policy": "Assign unique 1-based row IDs internally; preserve every source annotation ID"}
    for index, a in enumerate(d["annotations"], 1):
        a["source_annotation_id"] = a["id"]
        a["id"] = index
    return d


def upright_image(path, record):
    with Image.open(path) as im:
        im.load()  # Reject truncated/corrupt images; do not enable LOAD_TRUNCATED_IMAGES.
        result = ImageOps.exif_transpose(im).convert("RGB")
    expected = (record["width"], record["height"])
    if result.size != expected:
        raise ValueError(f"{path}: upright size {result.size} != COCO {expected}")
    return result


def download(annotations, workers=8):
    """Only original URLs from the user's COCO file; never substitute thumbnails."""
    annotations = Path(annotations).resolve()
    d = load_coco(annotations)
    root = annotations.parent

    def fetch(record):
        dst = safe_path(root, record["file_name"])
        if dst.exists():
            upright_image(dst, record)
            return "existing"
        url = record.get("flickr_url") or record.get("coco_url")
        if not url or not url.startswith("https://"):
            raise ValueError(f"No HTTPS original URL: {record['id']}")
        last = None
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=(15, 90))
                r.raise_for_status()
                with Image.open(io.BytesIO(r.content)) as im:
                    im.load()
                dst.parent.mkdir(parents=True, exist_ok=True)
                part = dst.with_suffix(dst.suffix + ".part")
                part.write_bytes(r.content)
                upright_image(part, record)
                part.replace(dst)
                return "downloaded"
            except Exception as exc:
                last = exc
                time.sleep(attempt + 1)
        raise RuntimeError(f"{record['file_name']}: {last}")

    counts, failures = Counter(), []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch, row): row for row in d["images"]}
        for n, future in enumerate(as_completed(futures), 1):
            row = futures[future]
            try:
                counts[future.result()] += 1
            except Exception as exc:
                failures.append({"image_id": row["id"], "file_name": row["file_name"], "error": str(exc)})
            if n % 50 == 0 or n == len(futures):
                print(f"Download {n}/{len(futures)}: {dict(counts)}, failures={len(failures)}", flush=True)
    report = {"counts": dict(counts), "failures": failures, "total": len(d["images"])}
    save_json(root / "download_report.json", report)
    if failures:
        raise RuntimeError("Download incomplete. See download_report.json; rerun to retry. No partial dataset will be prepared.")
    return report


class UnionFind:
    def __init__(self, ids):
        self.parent = {i: i for i in ids}

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def dhash(im):
    gray = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    value = 0
    for bit in (gray[:, 1:] > gray[:, :-1]).ravel():
        value = (value << 1) | int(bit)
    return value


def assign_groups(groups, seed):
    """Whole groups only. Deterministic search balances 70/15/15 image counts."""
    if len(groups) < 3:
        raise ValueError("Fewer than three independent groups: cannot form leakage-safe splits")
    rng = random.Random(seed)
    target = np.array([0.70, 0.15, 0.15]) * sum(len(g) for g in groups)
    best = None
    for _ in range(5000):
        order = list(groups)
        rng.shuffle(order)
        bins, counts = [[], [], []], np.zeros(3)
        for group in order:
            cost = [np.square((counts + np.eye(3)[s] * len(group) - target) / target).sum() for s in range(3)]
            chosen = int(np.argmin(cost))
            bins[chosen].extend(group)
            counts[chosen] += len(group)
        if any(not b for b in bins):
            continue
        score = float(np.square((counts - target) / target).sum())
        if best is None or score < best[0]:
            best = score, bins
    if best is None:
        raise ValueError("Could not create nonempty independent splits")
    return {iid: split for split, ids in zip(("train", "val", "test"), best[1]) for iid in ids}


def prepare(annotations, output, seed=SEED, groups_csv=None):
    """Fail on invalid inputs. Preserve the source, build a new dataset directory."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    annotations, output = Path(annotations).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Use a new directory; source is never deleted.")
    d = load_coco(annotations)
    images = {i["id"]: i for i in d["images"]}
    categories = {c["id"]: c for c in d["categories"]}
    if len(categories) != 60:
        raise ValueError("Expected official TACO's 60 categories. Review the class policy for a different dataset.")
    labels = defaultdict(list)
    clipped, duplicate_labels = [], []
    seen_labels = defaultdict(set)
    for a in d["annotations"]:
        if a["image_id"] not in images or a["category_id"] not in categories:
            raise ValueError(f"Orphan annotation {a['id']}")
        if a.get("iscrowd", 0):
            raise ValueError(f"Crowd annotation {a['id']} needs explicit policy")
        rec = images[a["image_id"]]
        w, h = rec["width"], rec["height"]
        if not (w > 0 and h > 0):
            raise ValueError(f"Invalid dimensions {rec['id']}")
        box = a["bbox"]
        if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
            raise ValueError(f"Invalid bbox {a['id']}")
        x, y, bw, bh = map(float, box)
        if bw <= 0 or bh <= 0:
            raise ValueError(f"Nonpositive bbox {a['id']}")
        x1, y1, x2, y2 = max(0., x), max(0., y), min(float(w), x + bw), min(float(h), y + bh)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"BBox outside image {a['id']}")
        if x1 != x or y1 != y or x2 != x + bw or y2 != y + bh:
            clipped.append({"annotation_id": a["id"], "original": box, "clipped": [x1, y1, x2-x1, y2-y1]})
        normalized = ((x1+x2)/2/w, (y1+y2)/2/h, (x2-x1)/w, (y2-y1)/h)
        row = "0 " + " ".join(f"{v:.10f}" for v in normalized)
        if row in seen_labels[rec["id"]]:
            duplicate_labels.append(a["id"])
            continue
        seen_labels[rec["id"]].add(row)
        labels[rec["id"]].append(row)

    uf = UnionFind(images)
    batch_first, pixels_first, bytes_first, url_first = {}, {}, {}, {}
    records, near_pairs = [], []
    source_groups = {}
    if groups_csv:
        import csv
        with Path(groups_csv).open(encoding="utf-8", newline="") as f:
            source_groups = {int(r["image_id"]): r["group_id"] for r in csv.DictReader(f)}
        if set(source_groups) != set(images):
            raise ValueError("groups CSV must cover every image ID exactly")
    group_first = {}
    for n, (iid, rec) in enumerate(sorted(images.items()), 1):
        src = safe_path(annotations.parent, rec["file_name"])
        im = upright_image(src, rec)
        pixel_sha = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
        byte_sha = sha256(src)
        batch = Path(rec["file_name"]).parts[0]
        for table, key in ((batch_first, batch), (pixels_first, pixel_sha), (bytes_first, byte_sha)):
            if key in table:
                uf.union(iid, table[key])
            else:
                table[key] = iid
        # Explicit capture/session IDs can join related images across TACO batches.
        if source_groups:
            key = source_groups[iid]
            if key in group_first:
                uf.union(iid, group_first[key])
            group_first[key] = iid
        for key in (rec.get("flickr_url"), rec.get("coco_url")):
            if key:
                if key in url_first:
                    uf.union(iid, url_first[key])
                url_first[key] = iid
        dh = dhash(im)
        for other in records:
            distance = (dh ^ int(other["dhash"], 16)).bit_count()
            if distance <= 4:
                uf.union(iid, other["image_id"])
                near_pairs.append({"image_ids": [other["image_id"], iid], "hamming_distance": distance})
        records.append({"image_id": iid, "source_file": rec["file_name"], "batch": batch,
                        "source_sha256": byte_sha, "pixel_sha256": pixel_sha, "dhash": f"{dh:016x}",
                        "width": rec["width"], "height": rec["height"], "objects": len(labels[iid])})
        if n % 100 == 0 or n == len(images):
            print(f"Verified and fingerprinted {n}/{len(images)}", flush=True)
    groups = defaultdict(list)
    for iid in sorted(images):
        groups[uf.find(iid)].append(iid)
    assignment = assign_groups(list(groups.values()), seed)
    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)
    for n, row in enumerate(records, 1):
        iid, split = row["image_id"], assignment[row["image_id"]]
        stem = f"taco_{iid:06d}"
        # EXIF-normalize once and remove orientation metadata. Full-resolution JPEG
        # keeps disk use practical on Colab; no coordinate-resizing is applied.
        im = upright_image(safe_path(annotations.parent, row["source_file"]), images[iid])
        dst = output / "images" / split / (stem + ".jpg")
        im.save(dst, quality=95, subsampling=0)
        text = "\n".join(labels[iid])
        (output / "labels" / split / (stem + ".txt")).write_text(text + ("\n" if text else ""), encoding="utf-8")
        row.update(split=split, group_id=uf.find(iid), image_path=dst.relative_to(output).as_posix(),
                   prepared_sha256=sha256(dst))
        if n % 100 == 0:
            print(f"Prepared {n}/{len(records)}", flush=True)
    config = {"path": str(output), "train": "images/train", "val": "images/val", "test": "images/test", "names": {0: "waste"}, "nc": 1}
    (output / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    save_json(output / "manifest.json", records)
    save_json(output / "category_mapping.json", [{**c, "target_id": 0, "target_name": "waste"} for c in d["categories"]])
    save_json(output / "annotation_id_mapping.json", [{"row_id": a["id"], "source_annotation_id": a["source_annotation_id"], "image_id": a["image_id"]} for a in d["annotations"]])
    save_json(output / "near_duplicate_pairs.json", near_pairs)
    report = {"status": "prepared", "seed": seed, "annotations_sha256": sha256(annotations),
              "source_images": len(images), "source_annotations": len(d["annotations"]),
              "source_categories": len(categories), "target_names": ["waste"],
              "annotation_id_policy": d["annotation_id_policy"],
              "retained_boxes": sum(len(v) for v in labels.values()),
              "clipped_boxes": clipped, "removed_duplicate_annotation_ids": duplicate_labels,
              "independent_groups": len(groups), "near_duplicate_pairs": len(near_pairs),
              "splits": {s: {"images": sum(r["split"] == s for r in records),
                                "boxes": sum(r["objects"] for r in records if r["split"] == s),
                                "batches": sorted({r["batch"] for r in records if r["split"] == s})} for s in ("train", "val", "test")},
              "grouping": "Whole TACO batches + byte/pixel duplicates + shared URLs + dHash distance <=4 + optional capture groups",
              "limitation": "TACO supplies no reliable capture-session metadata. Batch grouping and dHash screening reduce scene leakage but cannot prove absence of all related scenes. Inspect samples and supply groups CSV for known sessions."}
    save_json(output / "preparation_report.json", report)
    validate(output)
    # Twenty distinct images, sampled across all splits; generated from YOLO labels.
    chosen = []
    rng = random.Random(seed)
    for split, count in (("train", 8), ("val", 6), ("test", 6)):
        pool = [r for r in records if r["split"] == split]
        if len(pool) < count:
            raise ValueError("Not enough images for the required 20-sample grid")
        chosen.extend(rng.sample(pool, count))
    fig, axes = plt.subplots(5, 4, figsize=(20, 25))
    for ax, row in zip(axes.ravel(), chosen):
        path = output / row["image_path"]
        with Image.open(path) as im:
            scale = min(1., 640 / max(im.size))
            preview = im.resize((round(im.width*scale), round(im.height*scale)))
        ax.imshow(preview)
        for line in (output / "labels" / row["split"] / (path.stem + ".txt")).read_text().splitlines():
            _, cx, cy, bw, bh = map(float, line.split())
            w, h = preview.size
            ax.add_patch(Rectangle(((cx-bw/2)*w, (cy-bh/2)*h), bw*w, bh*h, fill=False, edgecolor="lime", linewidth=1.5))
            ax.text((cx-bw/2)*w, (cy-bh/2)*h, "waste", color="black", fontsize=7, bbox={"facecolor": "lime", "alpha": .7, "pad": .5})
        ax.set_title(f"{row['split']} | {row['source_file']} | {row['objects']} waste")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "annotated_samples_20.jpg", dpi=110)
    plt.close(fig)
    save_json(output / "visualized_image_ids.json", [r["image_id"] for r in chosen])
    print(json.dumps(report, indent=2), flush=True)
    return report


def validate(output):
    """Audit persisted files, not just in-memory conversion results."""
    output = Path(output).resolve()
    rows = json.loads((output / "manifest.json").read_text())
    config = yaml.safe_load((output / "data.yaml").read_text())
    if Path(config["path"]).resolve() != output or config["names"] != {0: "waste"} or config["nc"] != 1:
        raise ValueError("data.yaml mismatch")
    used = {k: {} for k in ("image_id", "group_id", "batch", "source_sha256", "pixel_sha256")}
    observed_images, observed_labels = set(), set()
    counts = Counter()
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated image ID in manifest")
    for r in rows:
        split = r["split"]
        if split not in ("train", "val", "test"):
            raise ValueError("Invalid split")
        for key, table in used.items():
            value = r[key]
            if value in table and table[value] != split:
                raise ValueError(f"Cross-split leakage: {key}={value}")
            table[value] = split
        path = safe_path(output, r["image_path"])
        if path.parent != output / "images" / split or sha256(path) != r["prepared_sha256"]:
            raise ValueError(f"Image modified or wrong path: {path}")
        with Image.open(path) as im:
            im.load()
            if im.size != (r["width"], r["height"]) or im.mode != "RGB":
                raise ValueError(f"Prepared image dimensions/mode changed: {path}")
        label = output / "labels" / split / (path.stem + ".txt")
        lines = label.read_text().splitlines()
        if len(lines) != r["objects"] or len(lines) != len(set(lines)):
            raise ValueError(f"Duplicate/missing labels: {label}")
        for line in lines:
            fields = line.split()
            if len(fields) != 5 or fields[0] != "0":
                raise ValueError(f"Bad class/columns: {label}")
            cx, cy, w, h = map(float, fields[1:])
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in (cx, cy, w, h)) or min(w, h) <= 0:
                raise ValueError(f"Bad normalized box: {label}")
            if min(cx-w/2, cy-h/2) < -1e-8 or max(cx+w/2, cy+h/2) > 1+1e-8:
                raise ValueError(f"Box crosses boundary: {label}")
        observed_images.add(path.resolve())
        observed_labels.add(label.resolve())
        counts[split] += 1
    for i, r in enumerate(rows):
        for other in rows[:i]:
            if r["split"] != other["split"] and (int(r["dhash"], 16) ^ int(other["dhash"], 16)).bit_count() <= 4:
                raise ValueError("Near duplicate across splits")
    actual_images = {p.resolve() for p in (output / "images").rglob("*") if p.is_file()}
    actual_labels = {p.resolve() for p in (output / "labels").rglob("*.txt")}
    if actual_images != observed_images or actual_labels != observed_labels or set(counts) != {"train", "val", "test"}:
        raise ValueError("Extra/missing files or empty split")
    result = {"status": "passed", "images_verified": len(rows), "labels_verified": len(rows),
              "boxes_verified": sum(r["objects"] for r in rows), "split_counts": dict(counts),
              "cross_split_image_id_overlap": 0, "cross_split_batch_overlap": 0,
              "cross_split_exact_duplicate_overlap": 0, "cross_split_near_duplicate_pairs": 0}
    save_json(output / "integrity_report.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def write_results_readme(dataset, run_dir, target):
    """Generate a real run report only from saved preparation/evaluation records."""
    dataset, run_dir, target = Path(dataset), Path(run_dir), Path(target)
    prep = json.loads((dataset / "preparation_report.json").read_text())
    integrity = json.loads((dataset / "integrity_report.json").read_text())
    result = json.loads((run_dir / "actual_results.json").read_text()) if (run_dir / "actual_results.json").exists() else None
    lines = ["# BinVision AI — Phase 1 actual run report", "",
             "One-class YOLOv8n waste detection. No frontend is included.", "",
             f"Source: {prep['source_images']} images, {prep['source_annotations']} annotations, {prep['source_categories']} categories merged to `0: waste`.",
             f"Retained boxes: {prep['retained_boxes']}. Clipped boxes: {len(prep['clipped_boxes'])}. Removed exact duplicate label rows: {len(prep['removed_duplicate_annotation_ids'])}.",
             f"Original annotations SHA-256: `{prep['annotations_sha256']}`.", "",
             "| Split | Images | Boxes |", "|---|---:|---:|"]
    lines += [f"| {s} | {v['images']} | {v['boxes']} |" for s, v in prep["splits"].items()]
    lines += ["", f"Integrity audit: **{integrity['status']}**. {prep['grouping']}.",
              prep['limitation'], "", "Twenty annotated samples: `annotated_samples_20.jpg`.", ""]
    if result and result.get("metrics"):
        lines += [f"Run status: **{result['status']}**.", "", "| Split | Precision | Recall | mAP50 | mAP50–95 |", "|---|---:|---:|---:|---:|"]
        for s, m in result["metrics"].items():
            lines.append(f"| {s} | {m['precision']:.6f} | {m['recall']:.6f} | {m['mAP50']:.6f} | {m['mAP50_95']:.6f} |")
        lines += ["", "Metrics use best.pt selected on validation, evaluated with conf=0.001 and NMS IoU=0.7.",
                  "Precision/recall are Ultralytics curve-summary metrics, not measurements at the browser's initial 0.25 threshold.",
                  "The test set is held out from training/model selection. Use test only for final reporting.",
                  "Full evidence: `actual_results.json`, `environment.json`, `pip_freeze.txt`, `results.csv`, `args.yaml`, evaluation plots, checkpoints."]
        if result.get("status") == "completed":
            lines += ["", f"Export: `browser_model/waste.onnx` ({result['onnx_bytes']} bytes), SHA-256 `{result['onnx_sha256']}`.",
                      f"ONNX checker and CPU ONNX Runtime prediction parity passed; maximum absolute error {result['onnx_parity_max_abs_error']:.8f}.",
                      "FP32, opset 17, static input [1,3,640,640], raw output [1,5,8400], no embedded NMS (for default imgsz=640).",
                      "See `browser_model/model_metadata.json` for exact tensor contract and preprocessing.",
                      "Browser/mobile inference speed and camera behavior are not yet tested."]
    else:
        lines += ["Training, precision, recall, mAP and ONNX export: **NOT RUN**. No trained model or measured scores are claimed."]
    lines += ["", "TACO is outdoor litter data; accuracy at the physical bin is unmeasured. Collect bin-camera positives and empty-bin/hand/background negatives, separate capture sessions across splits, and validate before a live demonstration.",
              "Detection is not a disposal-safety decision. Batteries, aerosols and broken glass may require special disposal; class `waste` does not authorize putting them in the general bin.", "",
              "Sources: [TACO](https://github.com/pedropro/TACO), [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/), [ONNX export](https://docs.ultralytics.com/integrations/onnx/).", ""]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")


def train_export(dataset, run_dir, epochs=60, batch=16, imgsz=640, resume=False, cache="ram"):
    """GPU-only real training. No synthetic results or CPU fallback."""
    import importlib.metadata
    import subprocess
    import torch
    from ultralytics import YOLO

    dataset, run_dir = Path(dataset).resolve(), Path(run_dir).resolve()
    validate(dataset)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required. In Colab select Runtime > Change runtime type > T4 GPU.")
    if not resume and run_dir.exists():
        raise FileExistsError("Use a fresh run_dir or --resume for this run's last.pt")
    if resume and not (run_dir / "weights" / "last.pt").is_file():
        raise FileNotFoundError("Cannot resume: last.pt is missing")
    run_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    packages = {k: importlib.metadata.version(k) for k in ("ultralytics", "torch", "torchvision", "numpy", "Pillow", "onnx", "onnxruntime")}
    provenance = {"started_utc": started, "python": sys.version, "platform": platform.platform(),
                  "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "packages": packages,
                  "dataset_annotations_sha256": json.loads((dataset / "preparation_report.json").read_text())["annotations_sha256"],
                  "manifest_sha256": sha256(dataset / "manifest.json"), "epochs_requested": epochs,
                  "imgsz": imgsz, "batch": batch, "seed": SEED, "resume": resume, "cache": cache}
    save_json(run_dir / ("resume_environment.json" if resume else "environment.json"), provenance)
    (run_dir / "pip_freeze.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    if resume:
        model = YOLO(str(run_dir / "weights" / "last.pt"))
        model.train(resume=True, device=0, cache=cache)
    else:
        model = YOLO("yolov8n.pt")
        model.train(data=str(dataset / "data.yaml"), epochs=epochs, imgsz=imgsz, batch=batch,
                    device=0, workers=2, seed=SEED, deterministic=True, optimizer="AdamW",
                    lr0=.001, patience=15, close_mosaic=10, cache=cache, amp=True,
                    project=str(run_dir.parent), name=run_dir.name, exist_ok=True, plots=True)
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        raise RuntimeError("Training did not produce best.pt")
    trained = YOLO(str(best))
    if trained.names != {0: "waste"}:
        raise ValueError(f"Checkpoint is not a one-class waste model: {trained.names}")
    results = {"status": "training_completed", "best_pt_sha256": sha256(best), "metrics": {}}
    for split in ("val", "test"):
        metrics = trained.val(data=str(dataset / "data.yaml"), split=split, imgsz=imgsz, batch=batch,
                              device=0, conf=.001, iou=.7, plots=True,
                              project=str(run_dir), name=f"eval_{split}", exist_ok=True)
        results["metrics"][split] = {"precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
                                      "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map)}
        save_json(run_dir / "actual_results.json", results)
    # FP32, static batch 1, no embedded NMS: simple ONNX Runtime Web contract.
    exported = Path(trained.export(format="onnx", imgsz=imgsz, batch=1, dynamic=False,
                                  simplify=False, opset=17, half=False, nms=False, device="cpu"))
    import onnx
    import onnxruntime as ort
    onnx.checker.check_model(onnx.load(str(exported)))
    session = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
    # Compare actual pre-NMS predictions on a real validation image, same tensor.
    row = next(r for r in json.loads((dataset / "manifest.json").read_text()) if r["split"] == "val")
    with Image.open(dataset / row["image_path"]) as im:
        im = im.convert("RGB")
        w, h = im.size
        ratio = min(imgsz/w, imgsz/h)
        nw, nh = round(w*ratio), round(h*ratio)
        pad_x, pad_y = (imgsz-nw)//2, (imgsz-nh)//2
        letterbox = Image.new("RGB", (imgsz, imgsz), (114, 114, 114))
        letterbox.paste(im.resize((nw, nh), Image.Resampling.BILINEAR), (pad_x, pad_y))
        tensor = np.asarray(letterbox, dtype=np.float32).transpose(2, 0, 1)[None] / 255.
    ort_out = session.run(None, {session.get_inputs()[0].name: tensor})[0]
    reference = YOLO(str(best)).model.cpu().float().eval()
    with torch.no_grad():
        pt_out = reference(torch.from_numpy(tensor))
        if isinstance(pt_out, (tuple, list)):
            pt_out = pt_out[0]
        pt_out = pt_out.cpu().numpy()
    if ort_out.shape != (1, 5, (imgsz//8)**2+(imgsz//16)**2+(imgsz//32)**2):
        raise ValueError(f"Unexpected YOLOv8 output shape: {ort_out.shape}")
    np.testing.assert_allclose(ort_out, pt_out, rtol=.001, atol=.01)
    model_dir = run_dir / "browser_model"
    model_dir.mkdir(exist_ok=True)
    shutil.copy2(exported, model_dir / "waste.onnx")
    contract = {"model": "waste.onnx", "sha256": sha256(exported), "classes": {0: "waste"},
                "input_name": session.get_inputs()[0].name, "input_shape": [1, 3, imgsz, imgsz],
                "input_dtype": "float32", "color": "RGB", "normalization": "divide by 255",
                "resize": "aspect-preserving letterbox, padding RGB 114; save scale and integer left/top padding",
                "output_name": session.get_outputs()[0].name, "output_shape": list(ort_out.shape),
                "output": "[batch, 4 + num_classes, candidates]; cx,cy,w,h in input pixels, then waste score; no objectness channel",
                "postprocess": "score filter, cxcywh to xyxy, IoU NMS, undo letterbox, clip to source dimensions",
                "initial_confidence": .25, "initial_nms_iou": .45,
                "threshold_note": "Starting values only; tune on validation/real-bin development scenes, never on test.",
                "message": "Waste detected", "onnx_opset": 17, "embedded_nms": False,
                "browser_status": "Export checked with ONNX checker and CPU ORT; browser performance not tested"}
    save_json(model_dir / "model_metadata.json", contract)
    results.update(status="completed", completed_utc=datetime.now(timezone.utc).isoformat(),
                   onnx_sha256=sha256(exported), onnx_bytes=exported.stat().st_size,
                   onnx_parity_max_abs_error=float(np.max(np.abs(pt_out-ort_out))),
                   browser_runtime_tested=False, provenance=provenance)
    save_json(run_dir / "actual_results.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("download")
    p.add_argument("--annotations", required=True)
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("prepare")
    p.add_argument("--annotations", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--groups-csv", help="Optional image_id,group_id CSV for known capture sessions")
    p = sub.add_parser("validate")
    p.add_argument("--dataset", required=True)
    p = sub.add_parser("train")
    p.add_argument("--dataset", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--cache", choices=("ram", "none"), default="ram")
    a = parser.parse_args()
    if a.command == "download":
        download(a.annotations, a.workers)
    elif a.command == "prepare":
        prepare(a.annotations, a.output, a.seed, a.groups_csv)
    elif a.command == "validate":
        validate(a.dataset)
    else:
        train_export(a.dataset, a.run_dir, a.epochs, a.batch, a.imgsz, a.resume, False if a.cache == "none" else "ram")


if __name__ == "__main__":
    main()
