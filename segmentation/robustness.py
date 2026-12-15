"""Source-only robustness training; never reads official competition images.

Feature-statistics mixing follows the idea of Zhou et al., MixStyle, ICLR 2021:
https://github.com/KaiyangZhou/mixstyle-release
No external weights or target-domain style images are used.
"""
import random
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from .data import SegmentationDataset


STRESS_MODES = ('clean', 'grayscale', 'low_contrast', 'dark', 'low_resolution')


def appearance(image, rng):
    """Preserve geometry and labels while varying rendering characteristics."""
    if rng.random() < 0.25:
        image = ImageOps.grayscale(image).convert('RGB')
    image = ImageEnhance.Color(image).enhance(rng.uniform(0.15, 1.7))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.5, 1.5))
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.6, 1.4))
    array = np.asarray(image, dtype=np.float32) / 255
    gamma = rng.uniform(0.65, 1.6)
    gains = np.array([rng.uniform(0.8, 1.2) for _ in range(3)])
    array = np.clip(array ** gamma * gains, 0, 1)
    image = Image.fromarray(np.uint8(array * 255))
    if rng.random() < 0.25:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.5)))
    if rng.random() < 0.25:
        w, h = image.size
        scale = rng.uniform(0.35, 0.8)
        image = image.resize((max(1, int(w*scale)), max(1, int(h*scale))), Image.Resampling.BILINEAR)
        image = image.resize((w, h), Image.Resampling.BILINEAR)
    return image


def stress_image(image, mode):
    """Deterministic held-out-source perturbations; masks are untouched."""
    if mode == 'clean':
        return image
    if mode == 'grayscale':
        return ImageOps.grayscale(image).convert('RGB')
    if mode == 'low_contrast':
        return ImageEnhance.Contrast(ImageEnhance.Color(image).enhance(0.2)).enhance(0.55)
    if mode == 'dark':
        array = np.asarray(image, dtype=np.float32) / 255
        return Image.fromarray(np.uint8(np.clip(array ** 1.7 * 0.75, 0, 1) * 255))
    if mode == 'low_resolution':
        w, h = image.size
        return image.resize((max(1, w//3), max(1, h//3)), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)
    raise ValueError(f'Unknown stress mode: {mode}')


class RobustDataset(SegmentationDataset):
    def __init__(self, *args, robust_training=False, stress='clean', **kwargs):
        super().__init__(*args, augment=False, **kwargs)
        if robust_training and any(row['split'] != 'train' for row in self.rows):
            raise ValueError('Robust training requires only the training split')
        if stress not in STRESS_MODES:
            raise ValueError('Invalid stress mode')
        if robust_training and stress != 'clean':
            raise ValueError('Stress validation is separate from training')
        self.robust_training, self.stress = robust_training, stress

    def __getitem__(self, index):
        row = self.rows[index]
        image = self.store.image(row['image']).convert('RGB')
        mask = self.store.image(row['mask'])
        if image.size != mask.size or mask.mode not in ('L', 'P', 'I', 'I;16'):
            raise ValueError(f'Invalid image/mask pair: {row["id"]}')
        if self.robust_training:
            for op in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM):
                if random.random() < 0.5:
                    image, mask = image.transpose(op), mask.transpose(op)
            k = random.randrange(4)
            if k:
                op = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)[k]
                image, mask = image.transpose(op), mask.transpose(op)
            # Zooming into labelled source crops increases object-scale diversity.
            if random.random() < 0.7:
                w, h = image.size
                ratio = random.uniform(0.45, 1.0)
                cw, ch = max(1, int(w*ratio)), max(1, int(h*ratio))
                x, y = random.randint(0, w-cw), random.randint(0, h-ch)
                image, mask = image.crop((x, y, x+cw, y+ch)), mask.crop((x, y, x+cw, y+ch))
        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)
        image = appearance(image, random) if self.robust_training else stress_image(image, self.stress)
        rgb, target = np.asarray(image, dtype=np.float32)/255, np.array(mask, dtype=np.int64)
        if not np.isin(target, [0, 1, 2, 3, 255]).all():
            raise ValueError('Invalid target class')
        return {'image': torch.from_numpy(((rgb-0.5)/0.5).transpose(2, 0, 1).copy()),
                'mask': torch.from_numpy(target), 'id': row['id']}


def mix_feature_statistics(x, probability=0.5, alpha=0.1):
    """Mix only batchwise source statistics, preserving spatial feature layout."""
    if len(x) < 2 or random.random() >= probability:
        return x
    original_dtype = x.dtype
    z = x.float()
    mean = z.mean((2, 3), keepdim=True).detach()
    std = (z.var((2, 3), keepdim=True, unbiased=False) + 1e-6).sqrt().detach()
    weight = torch.distributions.Beta(alpha, alpha).sample((len(z), 1, 1, 1)).to(z.device)
    permutation = torch.randperm(len(z), device=z.device)
    mixed_mean = weight*mean + (1-weight)*mean[permutation]
    mixed_std = weight*std + (1-weight)*std[permutation]
    return (((z-mean)/std)*mixed_std + mixed_mean).to(original_dtype)


def attach_mixstyle(model):
    """Training-only hooks; checkpoint keys and inference model are unchanged."""
    def hook(module, args, output):
        return mix_feature_statistics(output) if module.training else output
    return [model.encoders[i].register_forward_hook(hook) for i in (0, 1)]


def fixed_validation_rows(rows, count=384, seed=20261211):
    groups = {}
    for row in rows:
        groups.setdefault(row['id'].split('/')[0], []).append(row)
    rng = random.Random(seed)
    for values in groups.values():
        rng.shuffle(values)
    selected = []
    while len(selected) < min(count, len(rows)):
        for group in sorted(groups):
            if groups[group] and len(selected) < count:
                selected.append(groups[group].pop())
    return sorted(selected, key=lambda row: row['id'])
