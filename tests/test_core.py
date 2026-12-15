import numpy as np
import pytest
import torch
from PIL import Image
from segmentation.metrics import SegmentationMetrics
from segmentation.model import build_model
from segmentation.losses import segmentation_loss, boundary_targets
from predict import tiled_predict


def test_metrics_exact_counts_and_ignore():
    m = SegmentationMetrics()
    m.update(torch.tensor([0, 2, 2, 0, 3]), torch.tensor([0, 1, 2, 255, 3]))
    r = m.compute()
    assert r["pixel_accuracy"] == pytest.approx(0.75)
    assert r["miou"] == pytest.approx((1+0+0.5+1)/4)
    assert r["macro_dice"] == pytest.approx((1+0+2/3+1)/4)
    assert sum(map(sum, r["confusion_matrix"])) == 4


def test_metric_batch_partition_invariant():
    p, t = torch.tensor([0, 1, 2, 3, 2]), torch.tensor([0, 2, 2, 255, 1])
    a, b = SegmentationMetrics(), SegmentationMetrics()
    a.update(p, t)
    b.update(p[:2], t[:2])
    b.update(p[2:], t[2:])
    assert a.compute() == b.compute()


def test_absent_classes_and_all_ignore():
    m = SegmentationMetrics()
    m.update([0, 0], [0, 255])
    assert m.compute()["miou"] == 1
    assert m.compute()["per_class"]["water"]["iou"] is None
    blank = SegmentationMetrics()
    blank.update([3], [255])
    assert blank.compute()["miou"] is None


@pytest.mark.parametrize("context,boundary", [(False, False), (True, False), (False, True), (True, True)])
def test_model_loss_backward_odd_shapes(context, boundary):
    torch.set_num_threads(2)
    model = build_model({"width": 8, "context": context, "boundary": boundary})
    out = model(torch.randn(2, 3, 35, 49))
    assert out["logits"].shape == (2, 4, 35, 49)
    target = torch.randint(0, 4, (2, 35, 49))
    target[:, :3] = 255
    loss, _ = segmentation_loss(out, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.classifier.weight.grad is not None


def test_ignore_pixels_have_zero_gradient():
    logits = torch.randn(1, 4, 8, 8, requires_grad=True)
    target = torch.zeros(1, 8, 8, dtype=torch.long)
    target[:, :2] = 255
    loss, _ = segmentation_loss({"logits": logits}, target)
    loss.backward()
    assert logits.grad[:, :, :2].abs().sum() == 0


def test_no_edges_from_ignored_area():
    target = torch.zeros(1, 8, 8, dtype=torch.long)
    target[:, 2:4, 2:4] = 255
    edge, safe = boundary_targets(target)
    assert edge.sum() == 0
    assert not safe[:, 1:5, 1:5].any()


def test_pretrained_configuration_rejected():
    with pytest.raises(ValueError, match="forbidden"):
        build_model({"pretrained": True})


def test_sliding_window_restores_original_shape():
    class Constant(torch.nn.Module):
        def forward(self, x):
            logits = torch.zeros(len(x), 4, *x.shape[-2:], device=x.device)
            logits[:, 2] = 10
            return {"logits": logits}
    for shape in [(17, 23), (75, 93)]:
        image = Image.fromarray(np.zeros((*shape, 3), dtype=np.uint8))
        prediction = tiled_predict(Constant(), image, 32, 8, torch.device("cpu"), True)
        assert prediction.shape == shape
        assert (prediction == 2).all()


def test_boundary_metric_perfect_and_missing():
    from segmentation.metrics import BoundaryMetrics
    target = torch.zeros(1, 32, 32, dtype=torch.long)
    target[:, :, 16:] = 1
    perfect, missing = BoundaryMetrics(), BoundaryMetrics()
    perfect.update(target.clone(), target)
    missing.update(torch.zeros_like(target), target)
    assert perfect.compute()["boundary_f1"] == 1
    assert missing.compute()["boundary_f1"] == 0
