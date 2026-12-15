"""Fetch and authenticate small metadata for the pinned course dataset."""
import argparse
import hashlib
from pathlib import Path
import requests

REVISION = "809a459b5cdff5b73586d15b93bd26682a7d71eb"
TRUSTED_SUMS = "25388177033adc02aad72106b73088d4e4f7172724ca63ac41e543561c6953ee"
ENDPOINTS = ("https://huggingface.co", "https://hf-mirror.com")


def metadata(root, endpoint="https://hf-mirror.com"):
    if endpoint not in ENDPOINTS:
        raise ValueError("Use a documented dataset endpoint")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    def fetch(name, expected):
        path = root / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            return
        url = f"{endpoint}/datasets/emiliiia/SyntheWorld-Ground-Cover-4Class/resolve/{REVISION}/{name}"
        payload = bytearray()
        with requests.get(url, stream=True, timeout=(20, 60)) as response:
            response.raise_for_status()
            for chunk in response.iter_content(256 * 1024):
                payload.extend(chunk)
                if len(payload) > 32 * 1024**2:
                    raise ValueError("Metadata exceeds 32 MiB bound")
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Metadata SHA256 mismatch: {name}")
        temporary = path.with_suffix(path.suffix + ".metadata-partial")
        temporary.write_bytes(payload)
        temporary.replace(path)

    fetch("SHA256SUMS", TRUSTED_SUMS)
    sums = {line.split(maxsplit=1)[1].lstrip("*").removeprefix("./"): line.split()[0]
            for line in (root / "SHA256SUMS").read_text().splitlines()}
    for name in ("README.md", "class_map.json", "pairs.csv"):
        fetch(name, sums[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--endpoint", choices=ENDPOINTS, default="https://hf-mirror.com")
    args = parser.parse_args()
    metadata(args.root, args.endpoint)
    print("Pinned dataset metadata verified.")
