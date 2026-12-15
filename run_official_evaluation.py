"""Run the fixed official evaluation once the verified test archive arrives."""
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "official_runs/combined_epoch39_20261211"
ARCHIVE = ROOT / "official_test_images.zip"
EXPECTED_BYTES = 525274116
EXPECTED_SHA256 = "1bc8b9f97c723b75de3869c36c600e0c73c4fd7de9294a228825ab6ce5998a92"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def status(stage, **kwargs):
    state = {"stage": stage, "updated_utc": datetime.now(timezone.utc).isoformat(), **kwargs}
    temporary = RUN / "status.tmp"
    temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temporary.replace(RUN / "status.json")
    print(json.dumps(state), flush=True)


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    audit_only = "--audit-only" in sys.argv
    if (RUN / "submission.csv").exists() and not audit_only:
        raise RuntimeError("Refusing to overwrite an existing official submission")
    start = time.monotonic()
    while not ARCHIVE.exists() or ARCHIVE.stat().st_size != EXPECTED_BYTES:
        status("waiting_for_transfer", received_bytes=ARCHIVE.stat().st_size if ARCHIVE.exists() else 0,
               expected_bytes=EXPECTED_BYTES)
        if time.monotonic() - start > 3600:
            raise TimeoutError("Official input transfer did not complete within one hour")
        time.sleep(30)
    if digest(ARCHIVE) != EXPECTED_SHA256:
        raise ValueError("Official test archive hash mismatch")
    plan = json.loads((ROOT / "kaggle_evaluation_plan.json").read_text(encoding="utf-8"))
    for filename, expected in plan["source_sha256"].items():
        if digest(ROOT / filename) != expected:
            raise ValueError(f"Frozen source changed: {filename}")
    inputs_root = ROOT / "official_runs/official_test"
    inputs_root.mkdir(parents=True, exist_ok=True)
    with ZipFile(ARCHIVE) as archive:
        members = archive.infolist()
        if len(members) != 946:
            raise ValueError("Unexpected test archive entry count")
        for member in members:
            path = Path(member.filename)
            if len(path.parts) != 2 or path.parts[0] != "inputs" or path.suffix != ".png":
                raise ValueError("Unexpected test archive path")
            destination = (inputs_root / path).resolve()
            if not destination.is_relative_to(inputs_root.resolve()):
                raise ValueError("Archive path escapes input root")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(member))
    input_dir = inputs_root / "inputs"
    predictions = RUN / "predictions"
    commands = [
        [sys.executable, "predict.py", "--checkpoint", "runs/full_combined/best.pt",
         "--input", str(input_dir), "--output", str(predictions),
         "--tile", "512", "--overlap", "128", "--device", "cuda"],
        [sys.executable, "submission.py", "--predictions", str(predictions),
         "--output", str(RUN / "submission.csv")],
        [sys.executable, "audit_official_predictions.py", "--images", str(input_dir),
         "--predictions", str(predictions), "--csv", str(RUN / "submission.csv"),
         "--plan", "kaggle_evaluation_plan.json", "--output", str(RUN / "audit.json")],
    ]
    stages = ["predicting", "encoding_csv", "auditing"]
    timings = {}
    with (RUN / "inference.log").open("a" if audit_only else "w", encoding="utf-8") as log:
        for stage, command in zip(stages[2:] if audit_only else stages, commands[2:] if audit_only else commands):
            status(stage)
            log.write(json.dumps({"stage": stage, "command": command}) + "\n")
            log.flush()
            started = time.monotonic()
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            timings[stage] = time.monotonic() - started
    (RUN / "execution.json").write_text(json.dumps({"commands": commands, "seconds": timings,
        "audit_only_recovery": audit_only,
        "input_archive_sha256": EXPECTED_SHA256, "checkpoint_sha256": digest(ROOT / "runs/full_combined/best.pt"),
        "prediction_files": len(list((predictions / "masks").glob("*.png"))),
        "test_training_performed": False}, indent=2), encoding="utf-8")
    status("complete", submission_sha256=digest(RUN / "submission.csv"), seconds=timings)
    if audit_only:
        (RUN / "original_runner.log").write_text((ROOT / "official_runner.log").read_text(), encoding="utf-8")
    package = ROOT / "official_runs/combined_epoch39_20261211_results.zip"
    with ZipFile(package, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(RUN.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(RUN))
    print(json.dumps({"backup": str(package), "bytes": package.stat().st_size,
                      "sha256": digest(package)}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        RUN.mkdir(parents=True, exist_ok=True)
        status("failed", error=repr(error))
        raise
