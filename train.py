"""Train exclusively on the official training split, using random initialization."""
import argparse
import csv
import json
import math
import platform
import random
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from segmentation.data import SegmentationDataset, seed_worker
from segmentation.losses import segmentation_loss
from segmentation.metrics import SegmentationMetrics, BoundaryMetrics
from segmentation.model import build_model
from segmentation.utils import atomic_save, file_hash, load_checkpoint, seed_all, write_json


def run_epoch(model, loader, device, boundary_weight, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    metric = SegmentationMetrics()
    boundary_metric = BoundaryMetrics(tolerance=2) if not training else None
    total, samples = 0.0, 0
    parts = {"ce": 0.0, "dice_loss": 0.0, "boundary_loss": 0.0}
    with torch.set_grad_enabled(training):
        for batch in loader:
            x, y = batch["image"].to(device), batch["mask"].to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                outputs = model(x)
                loss, components = segmentation_loss(outputs, y, boundary_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            n = len(y)
            total += loss.item()*n
            samples += n
            for key, value in components.items():
                parts[key] += value*n
            metric.update(outputs["logits"].argmax(1), y)
            if boundary_metric is not None:
                boundary_metric.update(outputs["logits"].argmax(1), y)
    if not samples:
        raise ValueError("Empty data loader")
    return {"loss": total/samples, **{k: v/samples for k, v in parts.items()}, **metric.compute(),
            **(boundary_metric.compute() if boundary_metric is not None else {})}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/baseline.yaml")
    p.add_argument("--data-root", default="data/syntheworld")
    p.add_argument("--output", required=True)
    p.add_argument("--resume", default=None, help="Only a checkpoint made by this project")
    for name in ("epochs", "size", "width", "workers", "max-train", "max-val", "batch-size"):
        p.add_argument("--"+name, type=int)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--stop-after", type=int, default=None, help="Stop at an epoch boundary; resume later")
    args = p.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for key in ("epochs", "size", "workers", "max_train", "max_val", "batch_size"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.width is not None:
        config["model"]["width"] = args.width
    if config["epochs"] < 1 or config["size"] < 32 or config["batch_size"] < 1:
        raise ValueError("Invalid epochs/size/batch size")
    seed_all(config["seed"])
    root, output = Path(args.data_root), Path(args.output)
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise ValueError("Run directory is not empty; use a new directory or --resume")
    output.mkdir(parents=True, exist_ok=True)
    audit = json.loads((root / "audit.json").read_text(encoding="utf-8"))
    hashes = {s: file_hash(root / "manifests" / f"{s}.csv") for s in ("train", "validation")}
    if hashes != audit["manifest_hashes"]:
        raise ValueError("Manifests changed; run audit_data.py again")
    generator = torch.Generator().manual_seed(config["seed"])
    datasets = {s: SegmentationDataset(root, root / "manifests" / f"{s}.csv", s,
                                      config["size"], augment=s == "train",
                                      limit=config.get("max_train" if s == "train" else "max_val"))
                for s in ("train", "validation")}
    loaders = {s: DataLoader(ds, batch_size=config["batch_size"], shuffle=s == "train",
                            num_workers=config["workers"], pin_memory=args.device.startswith("cuda"),
                            worker_init_fn=seed_worker, generator=generator, persistent_workers=False)
               for s, ds in datasets.items()}
    device = torch.device(args.device)
    model = build_model(config["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    def schedule(epoch):
        warmup = min(config.get("warmup_epochs", 3), max(1, config["epochs"]//5))
        if epoch < warmup:
            return (epoch+1)/warmup
        fraction = (epoch-warmup)/max(1, config["epochs"]-warmup)
        return 0.05 + 0.95*0.5*(1+math.cos(math.pi*fraction))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start, best = 0, -1.0
    selection_metric = config.get("selection_metric", "macro_dice")
    if selection_metric not in ("miou", "macro_dice"):
        raise ValueError("selection_metric must be miou or macro_dice")
    if args.resume:
        state = load_checkpoint(args.resume)
        if state["config"] != config or state["manifest_hashes"] != hashes:
            raise ValueError("Resume requires identical configuration and data manifests")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start, best = state["epoch"], state["best_score"]
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch"])
        generator.set_state(state["rng"]["loader"])
        if device.type == "cuda" and state["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all(state["rng"]["cuda"])
        if not (output / "epochs.jsonl").exists():
            raise ValueError("Resume into the original output directory to preserve logs")
        logged = [json.loads(line)["epoch"] for line in (output / "epochs.jsonl").read_text().splitlines()]
        if logged and max(logged) != start:
            raise ValueError("Checkpoint and epoch logs disagree; recover into a clean copy before resuming")
    write_json(output / "config.json", config)
    write_json(output / "data_audit.json", audit)
    if (root / "download_manifest.json").exists():
        provenance = json.loads((root / "download_manifest.json").read_text(encoding="utf-8"))
        write_json(output / "dataset_provenance.json", provenance)
    source_digest = {str(f): file_hash(f) for f in sorted(Path(".").glob("*.py"))}
    source_digest.update({str(f): file_hash(f) for f in sorted(Path("segmentation").glob("*.py"))})
    write_json(output / "environment.json", {"python": platform.python_version(), "torch": torch.__version__,
                "cuda": torch.version.cuda, "device": str(device), "platform": platform.platform(),
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "parameters": sum(p.numel() for p in model.parameters()), "initialization": "random_from_scratch",
                "source_sha256": source_digest, "training_samples": len(datasets["train"]),
                "validation_samples": len(datasets["validation"])})
    with (output / "pip_freeze.txt").open("w", encoding="utf-8") as f:
        import sys
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
    fieldnames = ["epoch", "lr", "seconds", "train_loss", "val_loss", "train_miou", "val_miou",
                  "train_accuracy", "val_accuracy", "val_macro_dice"]
    for epoch in range(start, config["epochs"]):
        began, lr = time.perf_counter(), optimizer.param_groups[0]["lr"]
        train = run_epoch(model, loaders["train"], device, config["boundary_weight"], optimizer, scaler)
        val = run_epoch(model, loaders["validation"], device, config["boundary_weight"])
        if val["miou"] is None:
            raise ValueError("Validation has no valid labelled pixels")
        scheduler.step()
        improved = val[selection_metric] > best
        best = max(best, val[selection_metric])
        entry = {"epoch": epoch+1, "lr": lr, "seconds": time.perf_counter()-began,
                 "train": train, "validation": val}
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                 "config": config, "epoch": epoch+1, "best_score": best, "selection_metric": selection_metric,
                 "manifest_hashes": hashes, "initialization": "random_from_scratch",
                 "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                         "torch": torch.get_rng_state(), "loader": generator.get_state(),
                         "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}}
        if improved:
            atomic_save(state, output / "best.pt")
        atomic_save(state, output / "last.pt")
        with (output / "epochs.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, allow_nan=False)+"\n")
        csv_path = output / "metrics.csv"
        fresh = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if fresh:
                writer.writeheader()
            writer.writerow({"epoch": epoch+1, "lr": lr, "seconds": entry["seconds"],
                             "train_loss": train["loss"], "val_loss": val["loss"],
                             "train_miou": train["miou"], "val_miou": val["miou"],
                             "train_accuracy": train["pixel_accuracy"], "val_accuracy": val["pixel_accuracy"],
                             "val_macro_dice": val["macro_dice"]})
        print(json.dumps({"epoch": epoch+1, "train_loss": train["loss"], "val_miou": val["miou"],
                          "val_macro_dice": val["macro_dice"], "seconds": entry["seconds"]}), flush=True)
        write_json(output / "status.json", {"completed_epochs": epoch+1, "planned_epochs": config["epochs"],
                   "status": "complete" if epoch+1 == config["epochs"] else "in_progress",
                   "best_score": best, "selection_metric": selection_metric})
        if args.stop_after and epoch+1 >= args.stop_after:
            break


if __name__ == "__main__":
    main()
