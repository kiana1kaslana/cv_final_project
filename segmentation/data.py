import csv
import random
import io
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset


def read_manifest(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"id", "split", "image", "mask"} <= rows[0].keys():
        raise ValueError(f"Invalid/empty manifest: {path}")
    return rows


def safe_path(root, value):
    root = Path(root).resolve()
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path outside dataset: {value}")
    return path


class PairStore:
    """Read either extracted PNGs or the original official ZIP shards."""
    def __init__(self, root):
        self.root = Path(root)
        self.archives = {}

    def __getstate__(self):
        return {"root": self.root, "archives": {}}

    def archive_path(self, value):
        safe_path(self.root, value)
        parts = Path(value).parts
        if len(parts) < 3 or parts[0] not in ("train", "val") or not parts[1].startswith("part-"):
            raise ValueError(f"Unsupported official shard path: {value}")
        index = int(parts[1].split("-")[1])
        prefix, total = ("train", 24) if parts[0] == "train" else ("validation", 6)
        return self.root / "data" / f"{prefix}-{index:05d}-of-{total:05d}.zip"

    def exists(self, value):
        path = safe_path(self.root, value)
        if path.is_file():
            return True
        archive = self.archive_path(value)
        if not archive.is_file():
            return False
        if archive not in self.archives:
            self.archives[archive] = zipfile.ZipFile(archive)
        return value.replace("\\", "/") in self.archives[archive].NameToInfo

    def image(self, value):
        path = safe_path(self.root, value)
        if path.is_file():
            with Image.open(path) as image:
                return image.copy()
        archive = self.archive_path(value)
        if archive not in self.archives:
            self.archives[archive] = zipfile.ZipFile(archive)
        payload = self.archives[archive].read(value.replace("\\", "/"))
        with Image.open(io.BytesIO(payload)) as image:
            return image.copy()

    def close(self):
        for archive in self.archives.values():
            archive.close()
        self.archives.clear()

    def __del__(self):
        self.close()


class SegmentationDataset(Dataset):
    def __init__(self, root, manifest, split, size=512, augment=False, limit=None):
        if split not in ("train", "validation"):
            raise ValueError("Only train/validation are allowed; use predict.py for test images")
        self.root, self.size, self.augment = Path(root), int(size), augment
        self.store = PairStore(root)
        self.rows = read_manifest(manifest)
        allowed = {"train"} if split == "train" else {"validation", "val"}
        if any(row["split"] not in allowed for row in self.rows):
            raise ValueError(f"Manifest contains a split incompatible with {split}")
        if augment and split != "train":
            raise ValueError("Validation augmentation is forbidden")
        if limit:
            indices = random.Random(42).sample(range(len(self.rows)), min(limit, len(self.rows)))
            self.rows = [self.rows[i] for i in sorted(indices)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = self.store.image(row["image"]).convert("RGB")
        mask = self.store.image(row["mask"])
        if image.size != mask.size or mask.mode not in ("L", "P", "I", "I;16"):
            raise ValueError(f"Invalid image/mask pair: {row['id']}")
        if self.augment:
            for op in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM):
                if random.random() < 0.5:
                    image, mask = image.transpose(op), mask.transpose(op)
            k = random.randrange(4)
            if k:
                op = [None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                      Image.Transpose.ROTATE_270][k]
                image, mask = image.transpose(op), mask.transpose(op)
            if random.random() < 0.5:
                w, h = image.size
                scale = random.uniform(0.7, 1.0)
                cw, ch = max(1, int(w*scale)), max(1, int(h*scale))
                left, top = random.randint(0, w-cw), random.randint(0, h-ch)
                box = (left, top, left+cw, top+ch)
                image, mask = image.crop(box), mask.crop(box)
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.2))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.2))
            image = ImageEnhance.Color(image).enhance(random.uniform(0.65, 1.25))
            if random.random() < 0.15:
                image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 1.0)))
        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)
        target = np.array(mask, dtype=np.int64)
        if not np.isin(target, [0, 1, 2, 3, 255]).all():
            raise ValueError(f"Unknown mask ID: {row['id']}")
        rgb = np.array(image, dtype=np.float32) / 255.0
        # Fixed range scaling, not ImageNet/pretrained normalization.
        return {"image": torch.from_numpy(((rgb-0.5)/0.5).transpose(2, 0, 1).copy()),
                "mask": torch.from_numpy(target), "id": row["id"]}


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
