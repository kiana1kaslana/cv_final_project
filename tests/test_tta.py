import torch
from segmentation.tta import D4, transform, inverse, probabilities
from predict_d4 import D4Model


class Pointwise(torch.nn.Module):
    def forward(self, x):
        return {'logits': torch.cat((x, -x[:, :1]), 1)}


def test_all_inverse_transforms_on_asymmetric_arrays():
    x = torch.arange(2*3*7*7).reshape(2, 3, 7, 7)
    assert len({tuple(transform(x, *s).flatten().tolist()) for s in D4}) == 8
    for spec in D4:
        assert torch.equal(inverse(transform(x, *spec), *spec), x)


def test_probability_average_and_reused_tiler_softmax():
    x = torch.randn(2, 3, 7, 7)
    model = Pointwise()
    expected = model(x)['logits'].softmax(1)
    torch.testing.assert_close(probabilities(model, x, chunk_size=3), expected)
    torch.testing.assert_close(D4Model(model)(x)['logits'].softmax(1), expected)
