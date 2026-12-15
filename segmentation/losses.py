import torch
from torch.nn import functional as F


def boundary_targets(target):
    """4-neighbour transitions; ignore pixels and their 3x3 neighbourhood."""
    valid = target != 255
    edge = torch.zeros_like(valid)
    diff = (target[:, 1:] != target[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    edge[:, 1:] |= diff
    edge[:, :-1] |= diff
    diff = (target[:, :, 1:] != target[:, :, :-1]) & valid[:, :, 1:] & valid[:, :, :-1]
    edge[:, :, 1:] |= diff
    edge[:, :, :-1] |= diff
    safe = F.max_pool2d((~valid).float().unsqueeze(1), 3, 1, 1)[:, 0] == 0
    safe[:, 0] = safe[:, -1] = False
    safe[:, :, 0] = safe[:, :, -1] = False
    return edge.float(), safe


def segmentation_loss(outputs, target, boundary_weight=0.2):
    logits = outputs["logits"].float()
    valid = target != 255
    if not valid.any():
        return logits.sum()*0, {"ce": 0.0, "dice_loss": 0.0, "boundary_loss": 0.0}
    ce = F.cross_entropy(logits, target, ignore_index=255)
    safe_target = target.masked_fill(~valid, 0)
    onehot = F.one_hot(safe_target, 4).permute(0, 3, 1, 2).float() * valid[:, None]
    probabilities = logits.softmax(1) * valid[:, None]
    intersection = (probabilities*onehot).sum((0, 2, 3))
    denominator = probabilities.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    dice = 1 - ((2*intersection+1e-6)/(denominator+1e-6)).mean()
    boundary_loss = logits.sum()*0
    if outputs.get("boundary") is not None and boundary_weight:
        edge, boundary_valid = boundary_targets(target)
        if boundary_valid.any():
            truth = edge[boundary_valid]
            npos = truth.sum()
            positive_weight = ((truth.numel()-npos)/npos.clamp_min(1)).clamp(1, 20)
            boundary_loss = F.binary_cross_entropy_with_logits(
                outputs["boundary"][:, 0].float()[boundary_valid], truth,
                pos_weight=positive_weight)
    total = 0.5*ce + 0.5*dice + boundary_weight*boundary_loss
    return total, {"ce": ce.item(), "dice_loss": dice.item(), "boundary_loss": boundary_loss.item()}
