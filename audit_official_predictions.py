"""Verify official input coverage, original dimensions, frozen sources and CSV integrity."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.images).resolve()
    prediction_root = Path(args.predictions)
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    order = plan.get("rle_order", "F")
    if order not in ("C", "F"):
        raise ValueError("Invalid explicit RLE order")
    for name, expected in plan["source_sha256"].items():
        if sha256(name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in
                   {".png", ".jpg", ".jpeg", ".tif", ".tiff"})
    if not files or len({p.stem for p in files}) != len(files):
        raise ValueError("Input must contain images with unique stems")
    if "inputs" in plan:
        expected = {item["file"]: item["sha256"] for item in plan["inputs"]}
        actual = {p.relative_to(root).as_posix(): sha256(p) for p in files}
        if len(expected) != len(plan["inputs"]) or expected != actual:
            raise ValueError("Official inputs changed after freezing the inference plan")
    entries = json.loads((prediction_root / "prediction_manifest.json").read_text())["files"]
    by_input = {entry["input"].replace("\\", "/"): entry for entry in entries}
    expected_paths = {p.relative_to(root).as_posix() for p in files}
    if len(by_input) != len(entries) or set(by_input) != expected_paths:
        raise ValueError("Predictions do not match the exact official image list")
    # A detailed 1005px mask can legitimately exceed Python's 128 KiB default.
    csv.field_size_limit(32 * 1024 * 1024)
    with Path(args.csv).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["id", "class", "predicted"]:
            raise ValueError("Unexpected CSV header")
        rows = list(reader)
    by_id = {row["id"]: row for row in rows}
    expected_ids = {f"{p.stem}_{c}" for p in files for c in range(4)}
    if len(by_id) != len(rows) or set(by_id) != expected_ids:
        raise ValueError("CSV IDs do not exactly match official input image IDs")
    audited = []
    for source in files:
        relative = source.relative_to(root).as_posix()
        entry = by_input[relative]
        with Image.open(source) as image:
            width, height = image.size
        mask_path = (prediction_root / entry["mask"]).resolve()
        if not mask_path.is_relative_to(prediction_root.resolve()):
            raise ValueError("Mask path leaves prediction directory")
        with Image.open(mask_path) as image:
            mask = np.asarray(image)
        if mask.shape != (height, width) or not np.isin(mask, range(4)).all():
            raise ValueError(f"Mask dimensions or labels invalid: {relative}")
        coverage = np.zeros(width * height, dtype=np.uint8)
        flat_mask = mask.reshape(-1, order=order)
        for class_id in range(4):
            row = by_id[f"{source.stem}_{class_id}"]
            if int(row["class"]) != class_id:
                raise ValueError("CSV class field disagrees with ID")
            tokens = [int(t) for t in row["predicted"].split()]
            if len(tokens) % 2:
                raise ValueError("Unpaired RLE token")
            binary = np.zeros(width * height, dtype=np.uint8)
            previous_end = 0
            for start, length in zip(tokens[::2], tokens[1::2]):
                begin, end = start - 1, start - 1 + length
                if begin < previous_end or length <= 0 or end > binary.size:
                    raise ValueError("Invalid RLE range")
                binary[begin:end] = 1
                previous_end = end
            if not np.array_equal(binary.astype(bool), flat_mask == class_id):
                raise ValueError(f"RLE does not reconstruct mask: {row['id']}")
            coverage += binary
        if not np.all(coverage == 1):
            raise ValueError("Classes do not partition every pixel exactly once")
        audited.append({"input": relative, "shape": [height, width],
                        "input_sha256": sha256(source), "mask_sha256": sha256(mask_path)})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"passed": True, "images": len(files), "rows": len(rows),
        "csv_sha256": sha256(args.csv), "frozen_plan_sha256": sha256(args.plan),
        "frozen_sources_verified": True, "exact_input_coverage_verified": True,
        "original_dimensions_verified": True, "rle_round_trip_verified": True, "rle_order": order,
        "files": audited}, indent=2), encoding="utf-8")
    print(f"Audit passed: {len(files)} original-resolution images, {len(rows)} rows")


if __name__ == "__main__":
    main()
