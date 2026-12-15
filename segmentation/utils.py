import hashlib
import json
import os
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from . import PALETTE


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def colorize(mask):
    array = np.asarray(mask)
    rgb = np.zeros((*array.shape, 3), dtype=np.uint8)
    for i, color in enumerate(PALETTE):
        rgb[array == i] = color
    rgb[array == 255] = (255, 0, 255)
    return Image.fromarray(rgb)


def atomic_save(state, path):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_checkpoint(path, device="cpu"):
    # This project only loads checkpoints produced by its own training script.
    state = torch.load(path, map_location=device, weights_only=False)
    if state.get("initialization") != "random_from_scratch":
        raise ValueError("Expected a checkpoint from this project's scratch-training pipeline")
    return state
