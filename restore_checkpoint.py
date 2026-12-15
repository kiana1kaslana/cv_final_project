"""Install one authenticated release download at its expected location, without overwriting files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent

def verify(path, record):
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"Wrong size: {path}")
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != record["sha256"]:
            raise ValueError(f"Wrong SHA-256: {path}")

def restore(source):
    files = json.loads((ROOT / "release.json").read_text(encoding="utf-8"))["files"]
    if source.name not in files or source.suffix != ".pt":
        raise ValueError("Keep the original checkpoint filename from the release.")
    record = files[source.name]
    target = (ROOT / record["path"]).resolve()
    if not target.is_relative_to(ROOT / "runs") or target.suffix != ".pt":
        raise ValueError("Invalid destination in release manifest")
    verify(source, record)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as src, target.open("xb") as dest:
            shutil.copyfileobj(src, dest, 4 * 1024 * 1024)
    verify(target, record)
    print("SHA-256 verified:", target.relative_to(ROOT))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    restore(parser.parse_args().checkpoint)
