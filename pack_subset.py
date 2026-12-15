"""Prepare a deterministic official-split subset for transfer to an offline server."""
import argparse
import csv
import io
import json
import random
import zipfile
from pathlib import Path
from segmentation.data import read_manifest
from segmentation.utils import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="data/syntheworld")
    p.add_argument("--output", default="pilot_data.zip")
    p.add_argument("--train", type=int, default=512)
    p.add_argument("--validation", type=int, default=128)
    args = p.parse_args()
    root = Path(args.root)
    selected = {}
    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_STORED) as archive:
        for name in ["README.md", "class_map.json", "SHA256SUMS", "download_manifest.json"]:
            archive.write(root / name, name)
        for split, count in [("train", args.train), ("validation", args.validation)]:
            rows = read_manifest(root / "manifests" / f"{split}.csv")
            indices = sorted(random.Random(42).sample(range(len(rows)), min(count, len(rows))))
            rows = [rows[i] for i in indices]
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=["id", "split", "image", "mask"])
            writer.writeheader()
            writer.writerows(rows)
            archive.writestr(f"manifests/{split}.csv", stream.getvalue())
            for row in rows:
                for field in ("image", "mask"):
                    archive.write(root / row[field], row[field])
            selected[split] = [row["id"] for row in rows]
        archive.writestr("subset_selection.json", json.dumps({"seed": 42, "source": "first downloaded official shards",
                            "sample_ids": selected, "purpose": "pilot, not full-data final evaluation"}, indent=2))
    print({split: len(ids) for split, ids in selected.items()})


if __name__ == "__main__":
    main()
