import random
import numpy as np
import pytest
import torch
from PIL import Image
from segmentation.robustness import (appearance, stress_image, STRESS_MODES,
    mix_feature_statistics, attach_mixstyle, fixed_validation_rows, RobustDataset)
from segmentation.model import build_model
from test_data import fixture_data


def test_appearance_and_validation_preserve_dimensions_and_determinism():
    image = Image.fromarray(np.random.default_rng(1).integers(0, 256, (33, 47, 3), dtype=np.uint8))
    assert np.array_equal(appearance(image, random.Random(2)), appearance(image, random.Random(2)))
    for mode in STRESS_MODES:
        transformed = stress_image(image, mode)
        assert transformed.size == image.size
        assert transformed.mode == 'RGB'
        assert np.array_equal(transformed, stress_image(image, mode))


def test_mixstyle_has_finite_gradient_and_inference_is_exact():
    torch.set_num_threads(2)
    model = build_model({'width': 8})
    x = torch.randn(2, 3, 32, 32)
    model.eval()
    with torch.no_grad():
        before = model(x)['logits']
    keys = set(model.state_dict())
    handles = attach_mixstyle(model)
    with torch.no_grad():
        after = model(x)['logits']
    assert torch.equal(before, after)
    assert keys == set(model.state_dict())
    value = torch.ones(2, 8, 4, 4, requires_grad=True)
    mixed = mix_feature_statistics(value, probability=1)
    mixed.sum().backward()
    assert torch.isfinite(mixed).all() and torch.isfinite(value.grad).all()
    model.train()
    loss = model(x)['logits'].square().mean()
    loss.backward()
    assert torch.isfinite(model.classifier.weight.grad).all()
    for handle in handles:
        handle.remove()


def test_validation_subset_is_fixed_and_covers_source_archives():
    rows = [{'id': f'{g}/{i}', 'split': 'validation'} for g in ['a', 'b', 'c'] for i in range(10)]
    a = fixed_validation_rows(rows, 12)
    assert a == fixed_validation_rows(rows, 12)
    assert len({r['id'] for r in a}) == 12
    assert {g: sum(r['id'].startswith(g+'/') for r in a) for g in ['a','b','c']} == {'a':4,'b':4,'c':4}


def test_robust_training_rejects_validation_and_stress_keeps_labels(tmp_path):
    fixture_data(tmp_path)
    with pytest.raises(ValueError, match='training split'):
        RobustDataset(tmp_path, tmp_path/'manifests/validation.csv', 'validation', robust_training=True)
    masks=[]
    for mode in STRESS_MODES:
        ds=RobustDataset(tmp_path, tmp_path/'manifests/validation.csv', 'validation', size=32, stress=mode)
        masks.append(ds[0]['mask'])
    assert all(torch.equal(masks[0], x) for x in masks)
