"""Download pinned HF shards, verify SHA256 and generate an explicit subset manifest."""
import argparse
import csv
import json
import shutil
import zipfile
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from segmentation.utils import file_hash, write_json
from segmentation.data import safe_path
from prepare_server_metadata import REVISION, TRUSTED_SUMS

REPO = "emiliiia/SyntheWorld-Ground-Cover-4Class"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="data/syntheworld")
    p.add_argument("--train-shards", type=int, default=2)
    p.add_argument("--val-shards", type=int, default=1)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--discard-zips", action="store_true")
    p.add_argument("--expected-checksums-sha256", default=TRUSTED_SUMS,
                   help="Optional trusted hash of official SHA256SUMS, useful when using a mirror")
    args = p.parse_args()
    if not (1 <= args.train_shards <= 24 and 1 <= args.val_shards <= 6):
        p.error("train-shards: 1..24; val-shards: 1..6")
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    previous = root / "download_manifest.json"
    revision = args.revision
    if previous.exists():
        old_revision = json.loads(previous.read_text(encoding="utf-8"))["revision"]
        if revision and revision != old_revision:
            raise ValueError("Use a new data directory for a different dataset revision")
        revision = old_revision
    revision = HfApi().repo_info(REPO, repo_type="dataset", revision=revision, timeout=20).sha
    shards = ([f"data/train-{i:05d}-of-00024.zip" for i in range(args.train_shards)] +
              [f"data/validation-{i:05d}-of-00006.zip" for i in range(args.val_shards)])
    snapshot_download(REPO, repo_type="dataset", revision=revision, local_dir=root,
                      allow_patterns=["README.md", "class_map.json", "pairs.csv", "SHA256SUMS"],
                      max_workers=2)
    if args.expected_checksums_sha256 and file_hash(root / "SHA256SUMS") != args.expected_checksums_sha256:
        raise ValueError("Checksum manifest differs from the trusted official copy")
    checksums = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        checksums[filename.lstrip("*").removeprefix("./")] = digest
    extracted = root / "extracted"
    extracted.mkdir(exist_ok=True)
    verified = {}
    for name in shards:
        expected = checksums.get(name) or checksums.get(Path(name).name)
        if not expected:
            raise ValueError(f"No official checksum for {name}")
        marker = extracted / (Path(name).name + ".json")
        if marker.exists() and json.loads(marker.read_text())["sha256"] == expected:
            verified[name] = expected
            continue
        if shutil.disk_usage(root).free < 2*1024**3:
            raise RuntimeError("Less than 2 GiB free; choose a data directory with more space")
        snapshot_download(REPO, repo_type="dataset", revision=revision, local_dir=root,
                          allow_patterns=[name], max_workers=1)
        archive = root / name
        if file_hash(archive) != expected:
            raise ValueError(f"Checksum mismatch: {name}")
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                safe_path(root, item.filename)
                if (item.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Archive symlink is not supported")
            if shutil.disk_usage(root).free < sum(x.file_size for x in z.infolist()) + 1024**3:
                raise RuntimeError("Not enough free space to extract this shard")
            z.extractall(root)
        write_json(marker, {"sha256": expected})
        verified[name] = expected
        if args.discard_zips:
            archive.unlink()
        print(f"Verified and extracted {name}", flush=True)
    with (root / "pairs.csv").open(encoding="utf-8-sig", newline="") as f:
        source_rows = list(csv.DictReader(f))
    manifests = root / "manifests"
    manifests.mkdir(exist_ok=True)
    counts = {}
    for split, aliases in [("train", {"train"}), ("validation", {"val", "validation"})]:
        rows = [r for r in source_rows if r["split"] in aliases and
                safe_path(root, r["image"]).is_file() and safe_path(root, r["mask"]).is_file()]
        with (manifests / f"{split}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "split", "image", "mask"])
            writer.writeheader()
            writer.writerows({k: r[k] for k in writer.fieldnames} for r in rows)
        counts[split] = len(rows)
    write_json(previous, {"repo": REPO, "revision": revision, "verified_shards": verified,
                          "available_counts": counts, "pretrained_weights_downloaded": False})
    print(counts)


if __name__ == "__main__":
    main()
