"""Verify paired labels and reject train/validation RGB overlap before training."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from segmentation.data import read_manifest, safe_path, PairStore
from segmentation.utils import file_hash, write_json


def audit(root):
    root = Path(root)
    seen_ids, seen_rgb, seen_paths = {}, {}, {}
    store = PairStore(root)
    result = {"splits": {}, "manifest_hashes": {}, "exact_rgb_overlap": 0,
              "limitation": "Exact hashes cannot exclude nearby or similar scenes across splits."}
    for split in ("train", "validation"):
        manifest = root / "manifests" / f"{split}.csv"
        rows = read_manifest(manifest)
        counts = np.zeros(4, dtype=np.int64)
        ignored = 0
        shapes = set()
        for row in rows:
            if row["split"] not in ({"train"} if split == "train" else {"val", "validation"}):
                raise ValueError("Unexpected split in manifest")
            if row["id"] in seen_ids:
                raise ValueError(f"Duplicate sample ID: {row['id']}")
            seen_ids[row["id"]] = split
            image_path = safe_path(root, row["image"])
            if str(image_path) in seen_paths:
                raise ValueError(f"Repeated image path: {image_path}")
            seen_paths[str(image_path)] = split
            rgb = np.asarray(store.image(row["image"]).convert("RGB"))
            labels = np.asarray(store.image(row["mask"]))
            if labels.ndim != 2 or labels.shape != rgb.shape[:2]:
                raise ValueError(f"Shape mismatch: {row['id']}")
            if not np.isin(labels, [0, 1, 2, 3, 255]).all():
                raise ValueError(f"Unknown label: {row['id']}")
            rgb_hash = hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest()
            if rgb_hash in seen_rgb and seen_rgb[rgb_hash] != split:
                raise ValueError("Decoded RGB duplicate crosses train/validation split")
            seen_rgb[rgb_hash] = split
            shapes.add(tuple(labels.shape))
            counts += np.bincount(labels[labels != 255], minlength=4)
            ignored += int((labels == 255).sum())
        result["splits"][split] = {"samples": len(rows), "class_pixels": counts.tolist(),
                                    "ignored_pixels": ignored, "shapes": sorted(shapes)}
        result["manifest_hashes"][split] = file_hash(manifest)
    write_json(root / "audit.json", result)
    store.close()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="data/syntheworld")
    print(audit(p.parse_args().root))
