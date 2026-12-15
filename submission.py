"""Kaggle CSV: id,class,predicted; one-indexed, column-major RLE; four rows per image.

Verified against the official competition Evaluation section on 2026-12-10.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from segmentation.utils import write_json


def rle_encode(binary):
    flat = np.asarray(binary, dtype=np.uint8).reshape(-1, order="F")
    if not np.isin(flat, [0, 1]).all():
        raise ValueError("RLE input must be binary")
    padded = np.concatenate([[0], flat, [0]])
    changes = np.flatnonzero(padded[1:] != padded[:-1]) + 1
    changes[1::2] -= changes[::2]
    return " ".join(map(str, changes))


def rle_decode(encoded, shape):
    tokens = np.array([int(token) for token in encoded.split()], dtype=np.int64)
    if len(tokens) % 2:
        raise ValueError("RLE must have start/length pairs")
    size = int(np.prod(shape))
    flat = np.zeros(size, dtype=np.uint8)
    last_end = 0
    for start, length in tokens.reshape(-1, 2):
        begin, end = int(start)-1, int(start)-1+int(length)
        if begin < last_end or begin < 0 or length <= 0 or end > size:
            raise ValueError("Invalid or overlapping RLE run")
        flat[begin:end] = 1
        last_end = end
    return flat.reshape(shape, order="F")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", required=True, help="predict.py output directory")
    p.add_argument("--output", required=True)
    p.add_argument("--sample-submission", default=None, help="If supplied, verify exact row IDs and follow its order")
    args = p.parse_args()
    root = Path(args.predictions)
    manifest = json.loads((root / "prediction_manifest.json").read_text(encoding="utf-8"))
    rows, dimensions = {}, {}
    for entry in manifest["files"]:
        image_id = Path(entry["input"]).stem
        if image_id in dimensions:
            raise ValueError(f"Duplicate image stem: {image_id}")
        with Image.open(root / entry["mask"]) as image:
            mask = np.asarray(image)
        if mask.ndim != 2 or list(mask.shape) != entry["shape"] or not np.isin(mask, range(4)).all():
            raise ValueError(f"Invalid class mask: {image_id}")
        dimensions[image_id] = list(mask.shape)
        reconstruction = np.zeros_like(mask)
        coverage = np.zeros_like(mask, dtype=np.uint8)
        for class_id in range(4):
            encoded = rle_encode(mask == class_id)
            decoded = rle_decode(encoded, mask.shape)
            reconstruction[decoded.astype(bool)] = class_id
            coverage += decoded
            identifier = f"{image_id}_{class_id}"
            rows[identifier] = {"id": identifier, "class": class_id, "predicted": encoded}
        if not (coverage == 1).all() or not np.array_equal(reconstruction, mask):
            raise RuntimeError("RLE round-trip failed")
    identifiers = list(rows)
    if args.sample_submission:
        with open(args.sample_submission, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != ["id", "class", "predicted"]:
                raise ValueError("Unexpected sample submission schema")
            sample = list(reader)
        identifiers = [row["id"] for row in sample]
        if len(identifiers) != len(set(identifiers)) or set(identifiers) != set(rows):
            raise ValueError("Prediction IDs do not exactly match sample submission")
        if any(int(row["class"]) != rows[row["id"]]["class"] for row in sample):
            raise ValueError("Sample class IDs disagree with image IDs")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "class", "predicted"])
        writer.writeheader()
        writer.writerows(rows[identifier] for identifier in identifiers)
    write_json(output.with_suffix(".validation.json"), {"images": len(dimensions), "rows": len(rows),
               "round_trip_verified": True, "sample_ids_verified": bool(args.sample_submission),
               "image_shapes": dimensions, "submitted_to_kaggle": False,
               "source": "https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/overview"})
    print(f"Wrote {len(rows)} verified rows for {len(dimensions)} images")


if __name__ == "__main__":
    main()
