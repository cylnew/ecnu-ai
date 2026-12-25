"""Quick checks for the independently assembled Transformer."""
from manual_transformer import ManualTransformer
from train import torch


def check_masks():
    torch.manual_seed(42)
    source = torch.tensor([[1, 5, 2, 0]])
    target = torch.tensor([[1, 6, 7]])
    changed = target.clone()
    changed[0, -1] = 8
    for pre in (False, True):
        model = ManualTransformer((32, 32), pre=pre).eval()
        with torch.inference_mode():
            logits = model(source, target)
            torch.testing.assert_close(logits[:, :2], model(source, changed)[:, :2])
            torch.testing.assert_close(logits, model(source[:, :3], target), atol=1e-5, rtol=1e-5)


if __name__ == '__main__':
    check_masks()
    print('Pre-LN and Post-LN masks passed')
