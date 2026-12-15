"""Sequential, space-guarded HTTP staging with trusted official metadata.

Use when the server cannot reach huggingface.co. No Hub API requests are needed.
Small metadata is authenticated against the pinned official SHA256SUMS digest.
Never changes partitions or mounts.
"""
import argparse
import csv
import json
import shutil
import time
import zipfile
from pathlib import Path
import requests
from segmentation.data import safe_path, PairStore
from segmentation.utils import file_hash, write_json
from prepare_server_metadata import metadata

REVISION = "809a459b5cdff5b73586d15b93bd26682a7d71eb"
TRUSTED_SUMS = "25388177033adc02aad72106b73088d4e4f7172724ca63ac41e543561c6953ee"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--train-shards", type=int, default=1)
    p.add_argument("--val-shards", type=int, default=1)
    p.add_argument("--endpoint", default="https://hf-mirror.com")
    p.add_argument("--archive-only", action="store_true", help="Keep ZIPs and read samples without extracting")
    args = p.parse_args()
    if not (1 <= args.train_shards <= 24 and 1 <= args.val_shards <= 6):
        p.error("Invalid shard counts")
    if args.endpoint not in ("https://hf-mirror.com", "https://huggingface.co"):
        p.error("Use a documented dataset endpoint")
    root = Path(args.root)
    metadata(root, args.endpoint)
    if file_hash(root / "SHA256SUMS") != TRUSTED_SUMS:
        raise ValueError("Official checksum manifest identity mismatch")
    sums = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        sums[filename.lstrip("*").removeprefix("./")] = digest
    for name in ("README.md", "class_map.json", "pairs.csv"):
        if name in sums and file_hash(root / name) != sums[name]:
            raise ValueError(f"Metadata checksum failed: {name}")
    shards = (["data/train-00000-of-00024.zip", "data/validation-00000-of-00006.zip"] +
              [f"data/train-{i:05d}-of-00024.zip" for i in range(1, args.train_shards)] +
              [f"data/validation-{i:05d}-of-00006.zip" for i in range(1, args.val_shards)])
    markers = root / "extracted"
    markers.mkdir(exist_ok=True)
    reserve = 2*1024**3
    for name in shards:
        marker = markers / (Path(name).name+".json")
        archive = root / name
        if marker.exists() and json.loads(marker.read_text())["sha256"] == sums[name]:
            if not args.archive_only or archive.is_file():
                continue
        if args.archive_only and archive.is_file() and file_hash(archive) == sums[name]:
            with zipfile.ZipFile(archive) as z:
                for entry in z.infolist():
                    safe_path(root, entry.filename)
                required = sum(entry.file_size for entry in z.infolist())
            write_json(marker, {"sha256": sums[name], "uncompressed_bytes": required, "storage": "zip"})
            print(f"Reused independently verified ZIP: {name}", flush=True)
            continue
        archive.parent.mkdir(exist_ok=True)
        partial = archive.with_suffix(".partial")
        # Downloads and extraction are sequential. Never hold all ZIPs at once.
        if shutil.disk_usage(root).free < reserve + 700*1024**2:
            raise RuntimeError("Insufficient free space for next download plus 2 GiB reserve")
        url = f"{args.endpoint}/datasets/emiliiia/SyntheWorld-Ground-Cover-4Class/resolve/{REVISION}/{name}"
        for attempt in range(3):
            try:
                size = partial.stat().st_size if partial.exists() else 0
                headers = {"Range": f"bytes={size}-"} if size else {}
                with requests.get(url, headers=headers, stream=True, timeout=(20, 90)) as response:
                    response.raise_for_status()
                    append = response.status_code == 206 and size > 0
                    if append and not response.headers.get("Content-Range", "").startswith(f"bytes {size}-"):
                        raise ValueError("Unexpected HTTP range response")
                    downloaded = size if append else 0
                    began, last_update = time.monotonic(), 0.0
                    with partial.open("ab" if append else "wb") as f:
                        for chunk in response.iter_content(1024*1024):
                            if shutil.disk_usage(root).free < reserve:
                                raise RuntimeError("Stopping download to preserve 2 GiB free")
                            f.write(chunk)
                            downloaded += len(chunk)
                            if time.monotonic()-last_update > 10:
                                write_json(root / "download_progress.json", {"shard": name, "bytes": downloaded,
                                            "elapsed_seconds": time.monotonic()-began})
                                last_update = time.monotonic()
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(20*(attempt+1))
        if file_hash(partial) != sums[name]:
            raise ValueError(f"Downloaded archive checksum mismatch: {name}")
        partial.replace(archive)
        if args.archive_only:
            with zipfile.ZipFile(archive) as z:
                for entry in z.infolist():
                    safe_path(root, entry.filename)
                required = sum(entry.file_size for entry in z.infolist())
            write_json(marker, {"sha256": sums[name], "uncompressed_bytes": required, "storage": "zip"})
            print(f"Verified ZIP retained without extraction: {name}", flush=True)
            continue
        with zipfile.ZipFile(archive) as z:
            required = sum(entry.file_size for entry in z.infolist())
            free = shutil.disk_usage(root).free
            print(json.dumps({"shard": name, "archive_bytes": archive.stat().st_size,
                              "uncompressed_bytes": required, "free_before_extraction": free,
                              "reserve_bytes": reserve}), flush=True)
            if required + reserve > free:
                raise RuntimeError("Extraction refused: would breach 2 GiB reserve")
            for entry in z.infolist():
                safe_path(root, entry.filename)
                if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Archive symlink rejected")
            z.extractall(root)
        write_json(marker, {"sha256": sums[name], "uncompressed_bytes": required})
        archive.unlink()  # Only the just-verified archive downloaded by this script.
        print(f"Verified, extracted, removed archive: {name}", flush=True)
    with (root / "pairs.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    (root / "manifests").mkdir(exist_ok=True)
    counts = {}
    store = PairStore(root)
    for split, aliases in [("train", {"train"}), ("validation", {"val", "validation"})]:
        chosen = [r for r in rows if r["split"] in aliases and
                  store.exists(r["image"]) and store.exists(r["mask"])]
        with (root / "manifests" / f"{split}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "split", "image", "mask"])
            writer.writeheader()
            writer.writerows(chosen)
        counts[split] = len(chosen)
    write_json(root / "download_manifest.json", {"repo": "emiliiia/SyntheWorld-Ground-Cover-4Class",
               "revision": REVISION, "trusted_checksums_sha256": TRUSTED_SUMS, "counts": counts,
               "endpoint": args.endpoint, "pretrained_weights_downloaded": False})
    print(counts, flush=True)
    store.close()


if __name__ == "__main__":
    main()
