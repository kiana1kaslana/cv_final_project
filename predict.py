"""Generate original-resolution class-ID PNGs; this is NOT an official Kaggle encoder."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from segmentation.model import build_model
from segmentation.utils import colorize, load_checkpoint, write_json


def starts(length, tile, stride):
    return sorted(set(list(range(0, max(1, length-tile+1), stride)) + [max(0, length-tile)]))


@torch.inference_mode()
def tiled_predict(model, image, tile, overlap, device, flip=False):
    model.eval()
    array = np.asarray(image.convert("RGB"))
    h, w = array.shape[:2]
    pad_h, pad_w = max(0, tile-h), max(0, tile-w)
    array = np.pad(array, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    ph, pw = array.shape[:2]
    scores = np.zeros((4, ph, pw), dtype=np.float32)
    counts = np.zeros((ph, pw), dtype=np.float32)
    for y in starts(ph, tile, tile-overlap):
        for x in starts(pw, tile, tile-overlap):
            crop = (array[y:y+tile, x:x+tile].astype(np.float32)/255-0.5)/0.5
            tensor = torch.from_numpy(crop.transpose(2, 0, 1).copy())[None].to(device)
            logits = model(tensor)["logits"].float().softmax(1)
            if flip:
                other = model(tensor.flip(-1))["logits"].float().softmax(1).flip(-1)
                logits = 0.5*(logits+other)
            scores[:, y:y+tile, x:x+tile] += logits[0].cpu().numpy()
            counts[y:y+tile, x:x+tile] += 1
    if not (counts > 0).all():
        raise RuntimeError("Sliding windows left uncovered pixels")
    return (scores/counts[None]).argmax(0).astype(np.uint8)[:h, :w]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tile", type=int, default=None)
    p.add_argument("--overlap", type=int, default=None)
    p.add_argument("--flip", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    state = load_checkpoint(args.checkpoint)
    tile = args.tile or state["config"]["size"]
    overlap = args.overlap if args.overlap is not None else tile//4
    if tile < 32 or not 0 <= overlap < tile:
        p.error("Require tile >=32 and 0 <= overlap < tile")
    device = torch.device(args.device)
    model = build_model(state["config"]["model"]).to(device)
    model.load_state_dict(state["model"])
    source, output = Path(args.input), Path(args.output)
    files = sorted(f for f in source.rglob("*") if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}) if source.is_dir() else [source]
    if not files:
        raise ValueError("No input images")
    if source.is_dir() and output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Output must be outside the input tree")
    manifest = []
    for file in files:
        relative = file.relative_to(source) if source.is_dir() else Path(file.name)
        # Retain original extension in the filename to avoid same-stem collisions.
        mask_path = output / "masks" / Path(str(relative)+".png")
        color_path = output / "colors" / Path(str(relative)+".png")
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        color_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(file) as image:
            prediction = tiled_predict(model, image, tile, overlap, device, args.flip)
        Image.fromarray(prediction).save(mask_path)
        colorize(prediction).save(color_path)
        manifest.append({"input": str(relative), "mask": str(mask_path.relative_to(output)),
                         "shape": list(prediction.shape), "values": np.unique(prediction).tolist()})
    write_json(output / "prediction_manifest.json", {"files": manifest,
               "encoding": "8-bit PNG class IDs 0..3; not an official competition submission",
               "class_map": {"0": "other", "1": "buildings", "2": "water", "3": "trees"}})


if __name__ == "__main__":
    main()
