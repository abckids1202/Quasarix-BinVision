# BinVision AI frontend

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
