"""Verify and import the notebook's actual result ZIP into this project.

Usage: python import_colab_results.py C:/Users/charl/Downloads/BinVision_phase1_results.zip
Preserves raw Colab evidence and refuses to replace an existing local run.
"""
import argparse
import ast
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image
import onnxruntime as ort

from binvision_pipeline import save_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    archive = args.archive.resolve()
    evidence = root / "colab_evidence"
    run_rel = Path("runs/waste_yolov8n_seed42")
    target = root / run_rel
    if evidence.exists() or target.exists():
        raise FileExistsError("Colab evidence or the local run already exists. Preserve it and use a separate project copy for another import.")
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            dest = (evidence / item.filename).resolve()
            if not dest.is_relative_to(evidence.resolve()):
                raise ValueError(f"Unsafe archive member: {item.filename}")
        # Inspect required evidence before writing anything to the project.
        result = json.loads(z.read((run_rel / "actual_results.json").as_posix()))
        if result.get("status") != "completed":
            raise ValueError("The Colab run/export is incomplete; it cannot be reported as completed.")
        for split in ("val", "test"):
            for key in ("precision", "recall", "mAP50", "mAP50_95"):
                value = result["metrics"][split][key]
                if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"Invalid measured metric: {split}/{key}")
        prep = json.loads(z.read("dataset_reports/preparation_report.json"))
        local_prep = json.loads((root / "datasets/taco_waste/preparation_report.json").read_text())
        for key in ("annotations_sha256", "source_images", "source_annotations", "retained_boxes", "splits"):
            if prep[key] != local_prep[key]:
                raise ValueError(f"Local/Colab dataset mismatch: {key}")
        remote_manifest = json.loads(z.read("dataset_reports/manifest.json"))
        local_manifest = json.loads((root / "datasets/taco_waste/manifest.json").read_text())
        fields = ("image_id", "source_file", "source_sha256", "split", "group_id", "objects", "width", "height")
        signature = lambda rows: sorted(tuple(row[k] for k in fields) for row in rows)
        if signature(remote_manifest) != signature(local_manifest):
            raise ValueError("Local and Colab image identities/splits differ")
        integrity = json.loads(z.read("dataset_reports/integrity_report.json"))
        if integrity["status"] != "passed" or integrity["images_verified"] != len(local_manifest):
            raise ValueError("Colab integrity report did not pass")
        z.extractall(evidence)

    source_run = evidence / run_rel
    model = source_run / "browser_model/waste.onnx"
    metadata = json.loads((source_run / "browser_model/model_metadata.json").read_text())
    if sha256(model) != result["onnx_sha256"] or sha256(model) != metadata["sha256"]:
        raise ValueError("ONNX file checksum does not match saved evidence")
    if sha256(source_run / "weights/best.pt") != result["best_pt_sha256"]:
        raise ValueError("best.pt checksum does not match evaluation evidence")
    if model.stat().st_size != result["onnx_bytes"]:
        raise ValueError("ONNX model size differs from its result record")
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    if session.get_inputs()[0].shape != metadata["input_shape"]:
        raise ValueError("ONNX input shape differs from its tensor contract")
    names = session.get_modelmeta().custom_metadata_map.get("names")
    if names and ast.literal_eval(names) != {0: "waste"}:
        raise ValueError("Exported model is not a one-class waste detector")
    row = next(r for r in local_manifest if r["split"] == "val")
    size = metadata["input_shape"][2]
    with Image.open(root / "datasets/taco_waste" / row["image_path"]) as im:
        im = im.convert("RGB")
        ratio = min(size/im.width, size/im.height)
        width, height = round(im.width*ratio), round(im.height*ratio)
        canvas = Image.new("RGB", (size, size), (114, 114, 114))
        canvas.paste(im.resize((width, height), Image.Resampling.BILINEAR), ((size-width)//2, (size-height)//2))
        tensor = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.
    prediction = session.run(None, {session.get_inputs()[0].name: tensor})[0]
    if list(prediction.shape) != metadata["output_shape"] or not np.isfinite(prediction).all():
        raise ValueError("Local CPU inference produced an invalid output")
    if prediction[:, 4].min() < 0 or prediction[:, 4].max() > 1:
        raise ValueError("The waste scores are not probabilities")
    report = {"status": "passed", "archive_sha256": sha256(archive),
              "onnx_sha256": sha256(model), "dataset_source_and_split_match": True,
              "provider": "CPUExecutionProvider", "onnxruntime_version": ort.__version__,
              "smoke_image_id": row["image_id"], "input_shape": list(tensor.shape),
              "output_shape": list(prediction.shape), "all_outputs_finite": True,
              "max_waste_score": float(prediction[:, 4].max()),
              "note": "Functional local CPU smoke test; not a new accuracy or browser-speed measurement"}
    save_json(source_run / "local_import_verification.json", report)
    target.parent.mkdir(exist_ok=True)
    shutil.copytree(source_run, target)
    copied_archive = root / "BinVision_phase1_results.zip"
    if archive != copied_archive:
        shutil.copy2(archive, copied_archive)
    shutil.copy2(evidence / "COLAB_RESULTS.md", root / "COLAB_RESULTS.md")
    subprocess.check_call([sys.executable, str(root / "update_readme.py")], cwd=root)
    print(json.dumps(report, indent=2))
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
