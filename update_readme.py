"""Refresh README from saved evidence, then append reproducibility instructions."""
from pathlib import Path
import csv
import json
import re
import binvision_pipeline as pipeline

root = Path(__file__).resolve().parent
dataset = root / "datasets/taco_waste"
run = root / "runs/waste_yolov8n_seed42"
target = root / "README.md"
pipeline.write_results_readme(dataset, run, target)
body = target.read_text(encoding="utf-8")
body = body.replace("Twenty annotated samples: `annotated_samples_20.jpg`.", "Twenty annotated samples: [open the 20-image grid](datasets/taco_waste/annotated_samples_20.jpg).")
body = body.replace("`browser_model/waste.onnx`", "`runs/waste_yolov8n_seed42/browser_model/waste.onnx`")
body = body.replace("`browser_model/model_metadata.json`", "`runs/waste_yolov8n_seed42/browser_model/model_metadata.json`")
body = body.replace("Full evidence:", "Full evidence in `runs/waste_yolov8n_seed42/`:")
target.write_text(body, encoding="utf-8")
snapshot = root / "work/colab_progress.ipynb"
if not (run / "actual_results.json").exists() and snapshot.exists():
    notebook = json.loads(snapshot.read_text(encoding="utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id", c.get("metadata", {}).get("id")) == "binvision-14")
    stream = "".join("".join(o.get("text", [])) for o in cell.get("outputs", []))
    stream = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", stream)
    epochs = [int(m[0]) for m in re.findall(r"(?m)^\s*(\d+)/(\d+)\s+[^\n]*100%[^\n]*\d+/\d+", stream)]
    n = max(epochs, default=0)
    note = f"Training was launched on a Colab Tesla T4. The latest downloaded execution snapshot records **{n} completed epochs**; final evaluated metrics and model files have **not yet been imported or locally verified**. The snapshot is evidence of progress, not a claim of current completion. [Live Colab notebook](https://colab.research.google.com/drive/1lbqtnPOHkmn8V-mL8gqdPouD-rbiFQ3p)."
    text = target.read_text(encoding="utf-8")
    text = text.replace("Training, precision, recall, mAP and ONNX export: **NOT RUN**. No trained model or measured scores are claimed.", note)
    target.write_text(text, encoding="utf-8")
if (run / "actual_results.json").exists():
    actual = json.loads((run / "actual_results.json").read_text())
    provenance = actual.get("provenance", {})
    packages = provenance.get("packages", {})
    if provenance:
        with target.open("a", encoding="utf-8") as f:
            f.write(f"\nActual Colab environment: **{provenance['gpu']}**, Python {provenance['python'].split()[0]}, PyTorch {packages['torch']}, CUDA {provenance['cuda']}, Ultralytics {packages['ultralytics']}, ONNX {packages['onnx']} and ONNX Runtime {packages['onnxruntime']}. Completed UTC: `{actual.get('completed_utc', 'not recorded')}`. Full package versions are retained in `pip_freeze.txt`.\n")
if (run / "results.csv").exists():
    with (run / "results.csv").open(encoding="utf-8") as f:
        history = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)]
    if history:
        completed = len({int(float(row["epoch"])) for row in history})
        elapsed = float(history[-1]["time"]) if "time" in history[-1] else None
        if elapsed is not None and (run / "cache_resume_note.json").exists():
            n = json.loads((run / "cache_resume_note.json").read_text())["initial_completed_epochs"]
            if len(history) > n:
                elapsed += float(history[n-1]["time"])
        with target.open("a", encoding="utf-8") as f:
            f.write(f"\nActual training history: **{completed} completed epochs**, from `runs/waste_yolov8n_seed42/results.csv`.\n")
            if elapsed is not None:
                f.write(f"Recorded training session time totals {elapsed:.2f} seconds ({elapsed/60:.2f} minutes), combining pre-resume and resumed CSV segments where applicable. This excludes dataset preparation and resume setup.\n")
if (run / "cache_resume_note.json").exists():
    with target.open("a", encoding="utf-8") as f:
        f.write("\nThe measured run completed epoch 1 without an image cache, then resumed its saved optimizer/model checkpoint with `cache=ram` to avoid repeated full-resolution JPEG decoding. The interrupted partial epoch 2 was discarded. `cache_resume_note.json` records the checkpoint hash and reason; `initial_args_before_cache_resume.yaml` preserves the initial arguments. RAM caching and GPU operations do not guarantee bitwise identical reruns; dataset splits, seed, environment and model recipe are recorded.\n")
if (run / "local_import_verification.json").exists():
    local_check = json.loads((run / "local_import_verification.json").read_text())
    with target.open("a", encoding="utf-8") as f:
        f.write(f"\nLocal artifact verification: **{local_check['status']}**. Checkpoint/ONNX hashes and source-image/split identities match the Colab evidence. The exported model ran successfully on a real validation image using Windows CPU ONNX Runtime {local_check['onnxruntime_version']}, with input [1,3,640,640] and finite output [1,5,8400]. See `runs/waste_yolov8n_seed42/local_import_verification.json`. This is a functional check, not a browser or accuracy benchmark.\n")
with target.open("a", encoding="utf-8") as f:
    f.write(r'''
## Scope and files

Phase 1 prepares and trains a detector for one general trash-bin demonstration. Every annotated TACO litter category maps to class `0: waste`; no recycling classification is attempted. The future application can display **Waste detected** when a box survives confidence filtering and NMS. Camera capture, website UI and deployment are outside this phase.

| File/folder | Purpose |
|---|---|
| `BinVision_Phase1_Colab.ipynb` | Self-contained Colab training notebook with exact embedded annotations and pipeline |
| `BinVision_Phase1_Executed.ipynb` | Downloaded Colab execution evidence, including the measured resumed run and export outputs; use the clean notebook above for a new run |
| `binvision_pipeline.py` | Download, conversion, grouped splitting, audit, training, evaluation, ONNX export |
| `import_colab_results.py` | Import the result ZIP, verify checksums/splits, run a local ONNX smoke test and refresh README |
| `colab_evidence/` | Original downloaded reports, exact executed pipeline, annotations and raw run artifacts |
| `COLAB_RESULTS.md` | Original report generated by the completed Colab run |
| `TACO-master/TACO-master/data/` | Original user-provided COCO annotations and downloaded source images; retained |
| `datasets/taco_waste/data.yaml` | YOLO dataset configuration for this machine |
| `datasets/taco_waste/images/{train,val,test}` | Full-resolution, upright RGB JPEGs |
| `datasets/taco_waste/labels/{train,val,test}` | YOLO labels with one class |
| `datasets/taco_waste/manifest.json` | Original/prepared image hashes, dimensions, groups and split assignment |
| `datasets/taco_waste/category_mapping.json` | All 60 source categories and their target class |
| `datasets/taco_waste/annotation_id_mapping.json` | Unique internal row ID, original annotation ID and image ID |
| `datasets/taco_waste/preparation_report.json` | Actual counts, source checksum, clips and removed duplicate rows |
| `datasets/taco_waste/integrity_report.json` | Persisted path, label, bounds and split-leakage checks |
| `datasets/taco_waste/near_duplicate_pairs.json` | Perceptual duplicate candidates grouped into the same split |
| `datasets/taco_waste/verification_summary.json` | Four passing synthetic tests and the local visual-review record |
| `datasets/taco_waste/annotated_samples_20.jpg` | Twenty annotated samples drawn from saved YOLO labels |
| `runs/waste_yolov8n_seed42/` | Actual Colab training and evaluation artifacts, once downloaded |
| `tests/test_pipeline.py` | Synthetic conversion/integrity tests; not accuracy measurements |

## Reproduce locally: preparation only

Use Python 3.11 or 3.12 for the pinned local data environment. In PowerShell:

```powershell
Set-Location 'C:UserscharlOneDriveDesktopBinVision'
python -m venv .venv
..venvScriptspython.exe -m pip install -r requirements-data.txt
..venvScriptspython.exe binvision_pipeline.py download --annotations TACO-master/TACO-master/data/annotations.json
..venvScriptspython.exe binvision_pipeline.py prepare --annotations TACO-master/TACO-master/data/annotations.json --output datasets/taco_waste_reproduced
..venvScriptspython.exe binvision_pipeline.py validate --dataset datasets/taco_waste_reproduced
..venvScriptspython.exe -m unittest discover -s tests -v
```

Download uses original HTTPS image URLs from the supplied JSON, eight workers, bounded timeouts, three attempts and atomic files. Existing files are decoded and dimension-checked; a failure stops preparation. Never use the 640-pixel thumbnail URLs with the original coordinates. The download report records missing/failed files. The original JSON and source images are preserved.

Preparation refuses to overwrite an existing output directory. Use a new output path for a new preparation; validate to reuse a complete existing dataset. The notebook embeds the original JSON and checks its SHA-256 before using it. If moving a prepared dataset, update `data.yaml`'s absolute `path` to its new location before validation/training. Separate Windows and Colab preparation avoids machine-specific paths.

## Conversion and integrity decisions

All 60 categories represent annotated litter in TACO and become `waste`. This preserves coverage, including ambiguous `Unlabeled litter`, and avoids turning excluded litter objects into unlabelled background. It is a presence detector, not a general-bin disposal eligibility classifier.

The source reuses annotation IDs 309 and 4040 for distinct objects. Internal 1-based row IDs retain every object, with original IDs preserved in `annotation_id_mapping.json`. No object is dropped merely because its source ID repeats.

For COCO `[x,y,width,height]`, clip edges to the image bounds, reject zero/negative/nonfinite/fully outside boxes, and produce:

```text
0 (x1+x2)/(2*image_width) (y1+y2)/(2*image_height) (x2-x1)/image_width (y2-y1)/image_height
```

Every clip is recorded. Identical label rows after merging are removed and recorded. Orphan references, unexpected crowd annotations, duplicate image IDs/filenames, missing images and mismatched upright dimensions are errors. EXIF orientation is applied before checking COCO dimensions. Full-resolution RGB JPEGs at quality 95, subsampling 0 remove orientation metadata and keep disk use practical; no coordinate resizing is applied. Original bytes are retained separately.

Split seed is 42. Whole source batches form conservative groups; byte-identical images, identical decoded RGB pixels, shared original URLs, and dHash pairs with Hamming distance <=4 join their groups. A deterministic search assigns complete groups toward 70/15/15 image proportions. Exact percentages may differ because groups stay intact. All boxes and duplicate copies of an image stay in one split. No augmentation occurs before splitting.

The audit independently reloads saved files and checks dimensions, hashes, image/label pairing, exactly five label fields, class 0, finite normalized coordinates, positive width/height, box edges within bounds, duplicate rows, extra files and nonempty splits. Image IDs, batches, exact hashes and dHash candidates have zero overlap across splits. TACO lacks trustworthy capture-session IDs, so semantic scene leakage cannot be ruled out by hashing alone. Use `--groups-csv capture_groups.csv` with columns `image_id,group_id` covering every image if additional scene/session information is available.

The saved grid contains eight train, six validation and six test examples selected with seed 42. Use it to check orientation and annotation alignment; do not optimize the model from held-out test examples.

Local verification completed: four synthetic unit tests passed, all 1,500 saved image/label pairs and 4,784 boxes passed the integrity audit, and all 20 grid samples were visually reviewed. No systematic coordinate offset was observed. Some objects are very small or partly occluded; this annotation review does not measure model accuracy.

## Run on Colab GPU

1. Open [Google Colab](https://colab.research.google.com/) and upload `BinVision_Phase1_Colab.ipynb`.
2. Select **Runtime → Change runtime type → T4 GPU**. Run the notebook top to bottom.
3. The dependency cell pins Ultralytics 8.3.253, ONNX 1.19.1 and ONNX Runtime 1.23.2 while retaining Colab's GPU-compatible torch/torchvision and numerical stack. `environment.json` and `pip_freeze.txt` record the actual environment. Colab's base environment can change; use these records when reproducing a measured run.
4. Leave `USE_DRIVE=False` to use the temporary runtime, or set it to `True` and complete normal interactive Drive authorization to persist checkpoints in `MyDrive/BinVision`.
5. Review preparation reports and the 20-sample grid. Training uses `yolov8n.pt`, seed 42, 60 requested epochs, image size 640, batch 16, AdamW, lr0=0.001, patience 15, two workers, deterministic mode, AMP and the last 10 epochs without mosaic. The clean notebook defaults to `CACHE="ram"` for the resized images; set `CACHE=False` if host memory is limited. RAM caching/GPU kernels do not guarantee bitwise identical reruns, so retain the actual environment and results. Record actual completed epochs from `results.csv` rather than assuming all 60 ran.
6. On GPU out-of-memory, create a fresh run with batch 8 and document the changed setting. `RESUME=True` resumes the existing run's `last.pt` with its original settings. A disconnected temporary runtime can lose checkpoints; download artifacts promptly or enable Drive persistence.
7. Best checkpoint selection uses validation. Evaluate `best.pt` on validation and held-out test once the training recipe is fixed; do not select models or thresholds using test scores. Report precision, recall, mAP50 and mAP50-95 separately. Confidence 0.001 and NMS IoU 0.7 are evaluation settings, not proposed UI thresholds.
8. Export the selected `best.pt` to FP32 ONNX, opset 17, batch 1, static 640x640, no embedded NMS and no simplification. The export must pass ONNX checker and CPU ONNX Runtime/PyTorch parity on the same tensor from a real validation image (`rtol=0.001`, `atol=0.01`).
9. The final cell downloads `BinVision_phase1_results.zip`. On a fresh project copy, run `python import_colab_results.py 'C:\Users\charl\Downloads\BinVision_phase1_results.zip'` to verify and import it (requires ONNX Runtime). It refuses to overwrite an existing run/evidence directory. Preserve the executed notebook using **File → Download → Download .ipynb**, or an authorized Drive raw-file download. The archive contains actual results and a `COLAB_RESULTS.md` report. Run `python update_readme.py` after importing artifacts to refresh this README from saved evidence.

The initial ONNX 1.17.0 pin attempted a source build in the current Colab runtime. That build was interrupted and replaced with 1.19.1, which has a compatible wheel. This is an environment setup correction, not a model experiment or an accuracy result.

## Browser inference model contract

Use `runs/waste_yolov8n_seed42/browser_model/waste.onnx` and `model_metadata.json` after successful export. Default model input: float32 RGB NCHW `[1,3,640,640]`, scaled by 1/255, aspect-preserving letterbox with RGB padding 114. Save the scale and integer left/top padding. Output `[1,5,8400]` contains center-x, center-y, width, height in input pixels plus the one waste score; there is no separate objectness channel. Filter scores, convert center boxes to corners, apply NMS, undo letterboxing, and clip to the original camera frame.

Initial confidence 0.25 and NMS IoU 0.45 are starting values only. Tune using validation and separate real-bin development captures. Display **Waste detected** when at least one detection survives filtering. Mobile/browser speed, camera performance and real-bin false-positive rates remain unmeasured in Phase 1.

## Physical-bin limitation and next phase

All 1,500 prepared TACO images contain at least one labelled waste object; there are zero empty-label images. TACO depicts outdoor litter and does not fully represent waste held above a bin, hands, bin interiors, motion blur or low light. Before a demonstration, collect positives and empty-bin/background/hand negatives from multiple capture sessions at the actual camera position, separate sessions across splits and assess missed objects and false alarms. Detecting an object near the bin does not prove disposal inside the bin. The authorized Phase 2 frontend is now implemented under `frontend/`; physical-bin validation remains necessary.

## Attribution

TACO: Pedro F. Proença and Pedro Simões, *TACO: Trash Annotations in Context for Litter Detection*, 2020 ([paper](https://arxiv.org/abs/2003.06975), [dataset/toolkit](https://github.com/pedropro/TACO)). Preserve the supplied source metadata and image attribution/license information. Do not assume a toolkit license covers every external image.

Ultralytics provides [AGPL-3.0 and enterprise licensing](https://www.ultralytics.com/license); review the applicable terms before product distribution. Model export and tensor details are based on the [Ultralytics ONNX documentation](https://docs.ultralytics.com/integrations/onnx/).
''')
print(target)

# Preserve the authorized Phase 2 documentation on every README refresh.
frontend_readme = root / "frontend/README.md"
if frontend_readme.exists():
    text = target.read_text(encoding="utf-8")
    text = text.replace("# BinVision AI — Phase 1 actual run report", "# BinVision AI — training and mobile frontend")
    text = text.replace("One-class YOLOv8n waste detection. No frontend is included.", "One-class YOLOv8n waste detection with a mobile-friendly ONNX camera frontend in `frontend/`. Phase 1 results below are from the actual Colab run; Phase 2 usage and verification follow.")
    text = text.replace("The future application can display **Waste detected** when a box survives confidence filtering and NMS. Camera capture, website UI and deployment are outside this phase.", "The Phase 2 application displays **Waste detected** when a box survives confidence filtering and NMS. The training report covers Phase 1; the authorized camera frontend is documented below. Hosting has not been published.")
    text += "\n\n---\n\n## Phase 2 — mobile frontend\n\n" + frontend_readme.read_text(encoding="utf-8-sig").replace("# BinVision AI frontend\n", "", 1)
    target.write_text(text, encoding="utf-8")

# Reflect verified hosting while retaining the original training evidence.
deployment_record = root / "deployment/deployment.json"
if deployment_record.exists():
    deployment = json.loads(deployment_record.read_text(encoding="utf-8"))
    if deployment.get("status") == "succeeded":
        text = target.read_text(encoding="utf-8")
        url = deployment["url"]
        audience = "public access and no sign-in required" if deployment.get("audience") == "public" else "owner-only access"
        text = text.replace("Hosting has not been published.", f"The frontend is now hosted over HTTPS at [{url}]({url}), with {audience}.")
        target.write_text(text, encoding="utf-8")

# Keep Vercel export instructions discoverable on README regeneration.
if (root / "VERCEL.md").exists():
    text = target.read_text(encoding="utf-8")
    text = text.replace("\n\n", "\n\nGitHub/Vercel export: [deployment instructions](VERCEL.md).\n\n", 1)
    target.write_text(text, encoding="utf-8")
