"""Evaluate a saved scratch checkpoint on validation only, without parameter updates."""
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from segmentation.data import SegmentationDataset
from segmentation.model import build_model
from segmentation.utils import colorize, load_checkpoint, write_json, file_hash, seed_all
from train import run_epoch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default="data/syntheworld")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-val", type=int, default=None)
    p.add_argument("--examples", type=int, default=8)
    args = p.parse_args()
    device = torch.device(args.device)
    state = load_checkpoint(args.checkpoint)
    config = state["config"]
    seed_all(config.get('seed',42))
    model = build_model(config["model"]).to(device)
    model.load_state_dict(state["model"])
    root, output = Path(args.data_root), Path(args.output)
    manifest_hash = file_hash(root / 'manifests/validation.csv')
    if manifest_hash != state['manifest_hashes']['validation']:
        raise ValueError('Validation manifest differs from the checkpoint training protocol')
    output.mkdir(parents=True, exist_ok=True)
    dataset = SegmentationDataset(root, root / "manifests/validation.csv", "validation",
                                  config["size"], limit=args.max_val)
    loader = DataLoader(dataset, batch_size=config["batch_size"], num_workers=0)
    result = run_epoch(model, loader, device, config["boundary_weight"])
    result.update({"samples": len(dataset), "split": "synthetic_validation",
                   "checkpoint_epoch": state["epoch"], "resolution": config["size"],
                   "checkpoint_sha256": file_hash(args.checkpoint),
                   "validation_manifest_sha256": manifest_hash,
                   "evaluation_source_sha256": file_hash(__file__),
                   "official_kaggle_score": False})
    write_json(output / "metrics.json", result)
    with torch.inference_mode():
        for i in range(min(args.examples, len(dataset))):
            item = dataset[i]
            prediction = model(item["image"][None].to(device))["logits"].argmax(1)[0].cpu().numpy()
            rgb = Image.fromarray(np.uint8(np.clip((item["image"].permute(1, 2, 0).numpy()*0.5+0.5)*255, 0, 255)))
            size = config["size"]
            canvas = Image.new("RGB", (size*3, size+28), "white")
            draw = ImageDraw.Draw(canvas)
            for j, (title, im) in enumerate(zip(["Input", "Ground truth", "Prediction"],
                                               [rgb, colorize(item["mask"]), colorize(prediction)])):
                draw.text((j*size+8, 6), title, fill="black")
                canvas.paste(im, (j*size, 28))
            canvas.save(output / f"example_{i:03d}.png")
    print(result)


if __name__ == "__main__":
    main()
