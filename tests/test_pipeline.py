"""Small synthetic correctness checks; these are NOT model training results."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

spec = importlib.util.spec_from_file_location("pipeline", Path(__file__).parents[1] / "binvision_pipeline.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


class PipelineTests(unittest.TestCase):
    def test_group_assignment_is_deterministic_and_disjoint(self):
        groups = [list(range(i*10, (i+1)*10)) for i in range(15)]
        first = p.assign_groups(groups, 42)
        self.assertEqual(first, p.assign_groups(groups, 42))
        self.assertEqual(set(first.values()), {"train", "val", "test"})
        for group in groups:
            self.assertEqual(len({first[i] for i in group}), 1)

    def test_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                p.safe_path(tmp, "../outside.jpg")

    def test_too_few_groups_is_rejected(self):
        with self.assertRaises(ValueError):
            p.assign_groups([[1, 2], [3, 4]], 42)

    def test_conversion_duplicate_grouping_and_saved_label_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images, annotations = [], []
            rng = np.random.default_rng(23)
            first_pixels = None
            for i in range(90):
                name = f"batch_{i//6}/{i:04d}.png"
                path = root / name
                path.parent.mkdir(exist_ok=True)
                pixels = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
                if i == 0:
                    first_pixels = pixels.copy()
                if i == 6:
                    pixels = first_pixels.copy()  # Duplicate across two source batches.
                Image.fromarray(pixels).save(path)
                images.append(dict(id=i, width=64, height=64, file_name=name))
                annotations.append(dict(id=i+1, image_id=i, category_id=i%60,
                                        bbox=[-5, 5, 25, 20], iscrowd=0))
            annotations.append(dict(id=1, image_id=0, category_id=59,
                                    bbox=[-5, 5, 25, 20], iscrowd=0))
            source = root / "annotations.json"
            source.write_text(json.dumps(dict(images=images, annotations=annotations,
                                              categories=[dict(id=i, name=f"litter_{i}") for i in range(60)])))
            report = p.prepare(source, root / "prepared")
            self.assertEqual(report["retained_boxes"], 90)
            self.assertEqual(len(report["removed_duplicate_annotation_ids"]), 1)
            rows = json.loads((root / "prepared/manifest.json").read_text())
            self.assertEqual(rows[0]["split"], rows[6]["split"])
            label = root / "prepared/labels" / rows[0]["split"] / "taco_000000.txt"
            values = list(map(float, label.read_text().split()))
            np.testing.assert_allclose(values, [0, 10/64, 15/64, 20/64, 20/64], atol=1e-9)
            self.assertTrue((root / "prepared/annotated_samples_20.jpg").exists())
            self.assertEqual(len(json.loads((root / "prepared/visualized_image_ids.json").read_text())), 20)
            label.write_text("1 0.5 0.5 0.2 0.2\n")
            with self.assertRaisesRegex(ValueError, "Bad class"):
                p.validate(root / "prepared")


if __name__ == "__main__":
    unittest.main()
