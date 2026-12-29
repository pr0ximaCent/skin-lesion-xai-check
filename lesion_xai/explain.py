"""Two kinds of heatmap, and two reference maps that know nothing about the image."""

import numpy as np
import torch
import torch.nn.functional as F


def _scale(m):
    m = m - m.min()
    return m / m.max() if m.max() > 0 else m


def grad_cam(net, x, target):
    """Which regions of the last feature map pushed the model towards `target`?"""
    kept = {}
    hook = net.layer4.register_forward_hook(lambda _m, _i, out: kept.update(features=out))
    try:
        with torch.enable_grad():
            score = net(x[None])[0, target]
            grad = torch.autograd.grad(score, kept["features"])[0]
    finally:
        hook.remove()
    weights = grad.mean((2, 3), keepdim=True)
    cam = F.relu((weights * kept["features"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, x.shape[1:], mode="bilinear", align_corners=False)
    return _scale(cam[0, 0].detach().cpu().numpy())


def gradient_map(net, x, target, samples=16, noise=0.15):
    """Which pixels change the score most? Averaged over noisy copies to reduce speckle."""
    gen = torch.Generator().manual_seed(0)
    spread = noise * (x.max() - x.min()).item()
    batch = x[None] + spread * torch.randn(samples, *x.shape, generator=gen).to(x.device)
    batch.requires_grad_(True)
    with torch.enable_grad():
        grad = torch.autograd.grad(net(batch)[:, target].sum(), batch)[0]
    m = grad.abs().amax(1, keepdim=True).mean(0, keepdim=True)
    return _scale(F.avg_pool2d(m, 9, 1, 4)[0, 0].cpu().numpy())


def centre_map(size):
    """A blob in the middle. Lesions are usually centred, so this is hard to beat."""
    axis = np.linspace(-1, 1, size)
    return np.exp(-(axis[:, None] ** 2 + axis[None] ** 2) / (2 * 0.35**2))


METHODS = {"gradcam": grad_cam, "gradient": gradient_map}
