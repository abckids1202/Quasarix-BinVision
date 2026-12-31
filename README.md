# BinVision AI — training and mobile frontend

GitHub/Vercel export: [deployment instructions](VERCEL.md).

One-class YOLOv8n waste detection with a mobile-friendly ONNX camera frontend in `frontend/`. Phase 1 results below are from the actual Colab run; Phase 2 usage and verification follow.

Source: 1500 images, 4784 annotations, 60 categories merged to `0: waste`.
Retained boxes: 4784. Clipped boxes: 7. Removed exact duplicate label rows: 0.
Original annotations SHA-256: `812c2e3f0d336b437f276597715de2abb08bb8a641599c45f593d233ec66457b`.

| Split | Images | Boxes |
|---|---:|---:|
| train | 1060 | 3334 |
| val | 213 | 612 |
| test | 227 | 838 |

Integrity audit: **passed**. Whole TACO batches + byte/pixel duplicates + shared URLs + dHash distance <=4 + optional capture groups.
TACO supplies no reliable capture-session metadata. Batch grouping and dHash screening reduce scene leakage but cannot prove absence of all related scenes. Inspect samples and supply groups CSV for known sessions.

Twenty annotated samples: [open the 20-image grid](datasets/taco_waste/annotated_samples_20.jpg).

Run status: **completed**.

| Split | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| val | 0.675581 | 0.519608 | 0.547041 | 0.395064 |
| test | 0.596700 | 0.390215 | 0.419579 | 0.287945 |

Metrics use best.pt selected on validation, evaluated with conf=0.001 and NMS IoU=0.7.
Precision/recall are Ultralytics curve-summary metrics, not measurements at the browser's initial 0.25 threshold.
The test set is held out from training/model selection. Use test only for final reporting.
Full evidence in `runs/waste_yolov8n_seed42/`: `actual_results.json`, `environment.json`, `pip_freeze.txt`, `results.csv`, `args.yaml`, evaluation plots, checkpoints.

Export: `runs/waste_yolov8n_seed42/browser_model/waste.onnx` (12238374 bytes), SHA-256 `a366c938befdf150d5251775473096135de6bd8d85ded3d0d1a78f980486dee4`.
ONNX checker and CPU ONNX Runtime prediction parity passed; maximum absolute error 0.00209045.
FP32, opset 17, static input [1,3,640,640], raw output [1,5,8400], no embedded NMS (for default imgsz=640).
See `runs/waste_yolov8n_seed42/browser_model/model_metadata.json` for exact tensor contract and preprocessing.
Browser/mobile inference speed and camera behavior are not yet tested.

TACO is outdoor litter data; accuracy at the physical bin is unmeasured. Collect bin-camera positives and empty-bin/hand/background negatives, separate capture sessions across splits, and validate before a live demonstration.
Detection is not a disposal-safety decision. Batteries, aerosols and broken glass may require special disposal; class `waste` does not authorize putting them in the general bin.

Sources: [TACO](https://github.com/pedropro/TACO), [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/), [ONNX export](https://docs.ultralytics.com/integrations/onnx/).

Actual Colab environment: **Tesla T4**, Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, Ultralytics 8.3.253, ONNX 1.19.1 and ONNX Runtime 1.23.2. Completed UTC: `2026-12-31T08:57:06.815832+00:00`. Full package versions are retained in `pip_freeze.txt`.

Actual training history: **60 completed epochs**, from `runs/waste_yolov8n_seed42/results.csv`.
Recorded training session time totals 1166.34 seconds (19.44 minutes), combining pre-resume and resumed CSV segments where applicable. This excludes dataset preparation and resume setup.

The measured run completed epoch 1 without an image cache, then resumed its saved optimizer/model checkpoint with `cache=ram` to avoid repeated full-resolution JPEG decoding. The interrupted partial epoch 2 was discarded. `cache_resume_note.json` records the checkpoint hash and reason; `initial_args_before_cache_resume.yaml` preserves the initial arguments. RAM caching and GPU operations do not guarantee bitwise identical reruns; dataset splits, seed, environment and model recipe are recorded.

Local artifact verification: **passed**. Checkpoint/ONNX hashes and source-image/split identities match the Colab evidence. The exported model ran successfully on a real validation image using Windows CPU ONNX Runtime 1.20.1, with input [1,3,640,640] and finite output [1,5,8400]. See `runs/waste_yolov8n_seed42/local_import_verification.json`. This is a functional check, not a browser or accuracy benchmark.

## Scope and files

Phase 1 prepares and trains a detector for one general trash-bin demonstration. Every annotated TACO litter category maps to class `0: waste`; no recycling classification is attempted. The Phase 2 application displays **Waste detected** when a box survives confidence filtering and NMS. The training report covers Phase 1; the authorized camera frontend is documented below. The frontend is now hosted over HTTPS at [https://binvision-waste-detector.matthew-arsene-en.chatgpt.site](https://binvision-waste-detector.matthew-arsene-en.chatgpt.site), with public access and no sign-in required.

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


---

## Phase 2 — mobile frontend


Mobile-friendly camera detection using the **actual trained Phase 1 ONNX model**. Start/Stop controls, local inference, bounding boxes with waste confidence scores, a 5â€“95% confidence filter, and **Waste detected** when a filtered box is present. The labelled TACO sample runs the same model; it is not a live camera feed.

## Hosted HTTPS app

**Live URL: [https://binvision-waste-detector.matthew-arsene-en.chatgpt.site](https://binvision-waste-detector.matthew-arsene-en.chatgpt.site)**

Deployed through Sites on Cloudflare on 2026-12-31. The Site is public: anyone with the URL can open it without signing in. Open it in your phone's normal Chrome or Safari browser. Wait for **Detector ready**, choose **Start camera**, and allow camera access. Your PC and the local preview server do not need to stay running. The first visit downloads the model and runtime files; allow it to finish before testing.

Public access was verified on 2026-12-31 with anonymous HTTP 200 responses and a fresh browser context with no login cookies or authentication headers. The page loaded the model and displayed **Waste detected** on the sample without a sign-in redirect; evidence is `../work/https-qa/public-access-results.json`.

The hosted model checksum, JSON/JavaScript/WASM MIME types, HTTPS secure-context camera capability, 390px layout, actual sample inference and synthetic-camera start/stop were checked successfully. No uncaught app errors were observed; the existing headless ONNX Runtime CPU warning remains documented. The sample showed two retained boxes at the default threshold with top score 82%; this is a smoke check, not an accuracy result. Evidence is in `../work/https-qa/https-results.json` and `https-mobile-sample.png`. Physical phone/bin performance has not yet been measured.

Point the rear camera at the real bin area and test both waste and empty/background scenes. Use **Stop camera** when finished. Detection in the frame does not prove disposal into the bin. Camera frames stay on the phone. The deployment includes the browser app, model, runtime and labelled sample, not the training dataset or notebooks.

Deployment identity and version are recorded in `../deployment/deployment.json`; the deployment checkout and manifest are in `../deployment/site/`. The model and frontend have not been retrained during deployment.

## Run locally

Use Node.js 22.12+ (verified on 22.20.0) and npm. In PowerShell:

```powershell
cd C:\Users\charl\OneDrive\Desktop\BinVision\frontend
npm ci
npm run dev
```

Open **http://localhost:5173/**, wait for **Detector ready**, then choose **Start camera** and allow camera access. The rear camera is preferred on phones. Use **Stop camera** to release the stream. Camera capture also stops when the page is hidden or closed. No microphone is requested. Choose **Try a sample** to test the detector without camera permission.

The development server binds to localhost. Your phone's `localhost` refers to the phone, not this PC. For phone camera use, serve the production build over **HTTPS** on a static host. Plain `http://192.168...` camera access generally will not work. Do not open `index.html` through `file://`.

## Build and host

```powershell
npm run build
npm run preview -- --port 4173 --strictPort
```

The built site is `frontend/dist/`. Deploy **all its contents**, including `models/`, `ort/`, `samples/`, and the worker bundle, to an HTTPS static host. Relative paths support a subdirectory deployment. Serve `.wasm` as `application/wasm` and `.mjs`/`.js` as JavaScript. Workers must be allowed; if setting CSP, allow the same-origin scripts, workers, model fetches and WASM compilation (`wasm-unsafe-eval`). No backend, API key, CDN, external fonts or telemetry is used. Hosting is not published automatically.

First load downloads the 12.2 MB model plus the matching ONNX Runtime WASM resources. Cache these static files on your host; keep model and metadata together when updating. One WASM thread avoids a dependency on cross-origin isolation headers. Use a current browser with camera, Web Workers, WebAssembly and secure-context support. WebGPU is attempted when available, with a WASM fallback. Device speed determines inference cadence; there is no promised FPS.

## Model and inference contract

`npm run sync-assets` (also run by dev/build) verifies the model against the recorded SHA-256. On a clean Git clone, it uses the bundled `public/models/` export and sample; local training folders are optional. On the original training machine it can copy:

- `../runs/waste_yolov8n_seed42/browser_model/waste.onnx` to `public/models/waste.onnx`.
- The original `model_metadata.json` alongside it.
- Matching ONNX Runtime Web 1.23.2 runtime files to `public/ort/`.
- `../datasets/taco_waste/images/val/taco_000000.jpg` to the explicitly labelled sample.

Source model SHA-256: `a366c938befdf150d5251775473096135de6bd8d85ded3d0d1a78f980486dee4`. The browser checks this checksum before creating its inference session. Phase 1 model files and measured training metrics are preserved.

Frames are resized with an aspect-preserving 640Ã—640 letterbox, RGB padding 114, integer left/top padding, RGB channels in float32 NCHW order, divided by 255. The raw output is `[1,5,8400]`: input-pixel center x/y, width, height, and the waste score. There is **no objectness multiplication**. Postprocessing filters scores at 0.05, rejects invalid boxes, applies IoU NMS 0.45, then reverses the integer padding and rounded resize dimensions. Candidate processing is capped at the top 1,000 scores and 100 output boxes. The visible confidence filter starts at 25%; changing it immediately filters the last results. Thresholds are starting values, not tuned claims.

The video and overlay use the same `object-fit: contain` transform, including black bars. ResizeObserver redraws after resizing/orientation changes. Canvas labels avoid overlapping each other and the source label where space permits. Browser Canvas resizing can differ slightly from OpenCV preprocessing; outputs should not be treated as bit-identical to the Python evaluation.

Inference runs in a worker with only one frame in flight, so frames do not queue. The next inference starts 80 ms after the previous result. Video playback remains independent. The displayed milliseconds are the worker's session run and postprocessing duration, excluding capture/preprocessing; they are not total camera latency or a stable FPS benchmark. Stop, stale stream grants, interrupted streams, permission errors and page visibility are handled explicitly.

## Verify

```powershell
npm test
npm run build
# In a second terminal, keep the production preview running:
npm run preview -- --port 4173 --strictPort
# In the first terminal:
npx playwright install chromium
npm run test:browser
```

The browser tests launch an isolated headless Chromium with a **synthetic camera**, not your hardware camera. They use actual ONNX inference on the TACO sample and synthetic camera frames, and exercise confidence filtering, media track release, restart, delayed permission completion after Stop, permission denial, responsive layouts and model-load retry. Set `BINVISION_TEST_URL` to change the default `http://localhost:4173/`; set `BINVISION_QA_DIR` to redirect evidence (default `../work/frontend-qa/`). Do not run the injected-error camera tests against a deployed production site.

Verified on 2026-12-31: production build and six geometry/NMS tests passed. In-app browser: real sample inference using WebGPU, confidence filtering, mobile layout and pending camera cancellation passed; the hardware permission request remained pending, so hardware video was not claimed. Isolated Chromium: production sample and continuous synthetic-camera inference ran on WASM, with **12 automated browser checks passing**, saved in `../work/frontend-qa/results.json`. In that smoke run the sample produced two retained boxes at 25% threshold (top score 82%); the synthetic-camera worker reported 373 ms for one inference. These are observations from this machine, not accuracy or sustained-speed benchmarks. Viewports: 1440Ã—900, 390Ã—844, 320Ã—740 and 844Ã—390. No external requests, uncaught app errors or framework overlays were observed. ONNX Runtime emits a known `Unknown CPU vendor` warning in headless WASM; inference still completes. `npm audit` reported zero vulnerabilities at verification time.

Physical phone camera performance, Safari/iOS compatibility, real-bin detection accuracy and stable sustained FPS remain **unmeasured**. Phase 1 test recall was about 39%; a successful sample detection is not evidence that all waste will be detected. Validate with your bin, background, lighting and camera position before the demonstration. Detecting waste in view does not prove it entered the bin.

## Sample provenance and licenses

The supplied TACO validation image is original COCO image ID 0, `batch_1/000006.jpg`, source reference `https://img.tacodataset.org/img/33978196618.jpg`. Its supplied `license` field is null; preserve TACO/source metadata and verify image rights before public redistribution. The sample is a glass bottle on a table. It is used only as a clearly labelled test image, never represented as live video. See `public/samples/provenance.json`.

TACO attribution and Ultralytics model licensing are documented in the root README. Ultralytics offers AGPL-3.0 and enterprise terms; review the applicable terms before distribution. ONNX Runtime is MIT licensed; React is MIT licensed. Preserve applicable third-party notices when distributing.

References: [ONNX Runtime Web deployment](https://onnxruntime.ai/docs/tutorials/web/deploy.html), [WebGPU execution provider](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html), [runtime flags](https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html), [browser camera secure-context requirements](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia#privacy_and_security).

## GitHub and Vercel export

See [VERCEL.md](../VERCEL.md) for the `frontend` Root Directory configuration and import steps. A clean Git clone includes the model and labelled sample; `runs/` and `datasets/` are not required for the frontend build. Generated ORT binaries are rebuilt from the pinned npm dependency.
