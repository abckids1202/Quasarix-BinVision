# BinVision AI — Phase 1 actual run report

One-class YOLOv8n waste detection. No frontend is included.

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

Twenty annotated samples: `annotated_samples_20.jpg`.

Run status: **completed**.

| Split | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| val | 0.675581 | 0.519608 | 0.547041 | 0.395064 |
| test | 0.596700 | 0.390215 | 0.419579 | 0.287945 |

Metrics use best.pt selected on validation, evaluated with conf=0.001 and NMS IoU=0.7.
Precision/recall are Ultralytics curve-summary metrics, not measurements at the browser's initial 0.25 threshold.
The test set is held out from training/model selection. Use test only for final reporting.
Full evidence: `actual_results.json`, `environment.json`, `pip_freeze.txt`, `results.csv`, `args.yaml`, evaluation plots, checkpoints.

Export: `browser_model/waste.onnx` (12238374 bytes), SHA-256 `a366c938befdf150d5251775473096135de6bd8d85ded3d0d1a78f980486dee4`.
ONNX checker and CPU ONNX Runtime prediction parity passed; maximum absolute error 0.00209045.
FP32, opset 17, static input [1,3,640,640], raw output [1,5,8400], no embedded NMS (for default imgsz=640).
See `browser_model/model_metadata.json` for exact tensor contract and preprocessing.
Browser/mobile inference speed and camera behavior are not yet tested.

TACO is outdoor litter data; accuracy at the physical bin is unmeasured. Collect bin-camera positives and empty-bin/hand/background negatives, separate capture sessions across splits, and validate before a live demonstration.
Detection is not a disposal-safety decision. Batteries, aerosols and broken glass may require special disposal; class `waste` does not authorize putting them in the general bin.

Sources: [TACO](https://github.com/pedropro/TACO), [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/), [ONNX export](https://docs.ultralytics.com/integrations/onnx/).
