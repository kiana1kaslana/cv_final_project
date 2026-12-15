"""Use unchanged tiled inference with fixed D4 probability averaging per tile."""
import torch
import predict
from segmentation.tta import probabilities

original_build_model = predict.build_model


class D4Model(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def load_state_dict(self, state_dict, strict=True):
        return self.model.load_state_dict(state_dict, strict=strict)

    def forward(self, x):
        # The reused tiler applies softmax; log probabilities preserve the average.
        return {'logits': probabilities(self.model, x).clamp_min(1e-30).log()}


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    predict.build_model = lambda config: D4Model(original_build_model(config))
    predict.main()
