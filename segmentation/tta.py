"""Fixed D4 probability averaging, with exact inverse spatial transforms."""
import torch

D4 = tuple((rotation, reflection) for reflection in (False, True) for rotation in range(4))


def transform(x, rotation, reflection):
    x = x.flip(-1) if reflection else x
    return torch.rot90(x, rotation, (-2, -1))


def inverse(x, rotation, reflection):
    x = torch.rot90(x, -rotation, (-2, -1))
    return x.flip(-1) if reflection else x


@torch.inference_mode()
def probabilities(model, x, d4=True, chunk_size=4):
    if chunk_size < 1 or x.shape[-1] != x.shape[-2]:
        raise ValueError('Require square tiles and positive chunk size')
    specs = D4 if d4 else D4[:1]
    views = torch.cat([transform(x, *spec) for spec in specs])
    predictions = torch.cat([model(batch)['logits'].float().softmax(1)
                             for batch in views.split(chunk_size)])
    restored = [inverse(p, *spec) for p, spec in zip(predictions.split(len(x)), specs)]
    return torch.stack(restored).mean(0)
