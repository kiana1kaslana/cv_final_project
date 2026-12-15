"""Run a resumable full-data factorial study, sequentially on one GPU."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from segmentation.utils import write_json


def run(arguments):
    print("RUN", " ".join(map(str, arguments)), flush=True)
    subprocess.run([sys.executable, *map(str, arguments)], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default="/data/ground_cover/syntheworld")
    p.add_argument("--wait-pid", type=int, default=None, help="Wait for this existing pilot download process")
    p.add_argument("--download", action="store_true")
    p.add_argument("--download-workers",type=int,default=1)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    status_path = Path("runs/full_study_status.json")
    try:
        if args.wait_pid:
            while Path(f"/proc/{args.wait_pid}").exists():
                command = Path(f"/proc/{args.wait_pid}/cmdline").read_bytes()
                if b"stage_server_data.py" not in command:
                    break
                time.sleep(15)
        if args.download:
            write_json(status_path, {"stage": "downloading", "complete": False})
            if args.download_workers>1:
                run(["stage_parallel_data.py","--root",args.data_root,"--workers",args.download_workers])
            else:
                run(["stage_server_data.py", "--root", args.data_root, "--archive-only", "--train-shards", 24, "--val-shards", 6])
        write_json(status_path, {"stage": "auditing", "complete": False})
        run(["audit_data.py", "--root", args.data_root])
        audit = json.loads((Path(args.data_root) / "audit.json").read_text())
        if audit["splits"]["train"]["samples"] != 24080 or audit["splits"]["validation"]["samples"] != 6020:
            raise ValueError("Full study requires exactly 24080 training and 6020 validation pairs")
        for variant in ["baseline", "context", "boundary", "combined"]:
            output = Path("runs") / f"full_{variant}"
            status = json.loads((output / "status.json").read_text()) if (output / "status.json").exists() else {}
            write_json(status_path, {"stage": "training", "variant": variant, "complete": False})
            if status.get("status") != "complete":
                arguments = ["train.py", "--config", f"configs/{variant}.yaml", "--data-root", args.data_root,
                             "--output", output, "--epochs", args.epochs, "--batch-size", args.batch_size,
                             "--workers", args.workers]
                if (output / "last.pt").exists():
                    arguments += ["--resume", output / "last.pt"]
                run(arguments)
            write_json(status_path, {"stage": "evaluating", "variant": variant, "complete": False})
            run(["evaluate.py", "--checkpoint", output / "best.pt", "--data-root", args.data_root,
                 "--output", output / "evaluation", "--examples", 12])
            try:
                run(["plot_logs.py", output])
            except subprocess.CalledProcessError as error:
                # Plotting can be repeated locally from intact CSV/JSON logs.
                write_json(output/'plot_status.json',{'status':'failed','error':str(error)})
        write_json(status_path, {"stage": "full_factorial_complete", "complete": True,
                                "official_test_evaluation": "pending"})
    except Exception as error:
        write_json(status_path, {"stage": "failed", "complete": False,
                                "error": f"{type(error).__name__}: {error}"})
        raise


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "6")
    main()
