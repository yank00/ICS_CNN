"""Grad-CAM: показує, які ділянки зображення найбільше вплинули на рішення мережі."""
import torch
import torch.nn.functional as F


def grad_cam(model, x: torch.Tensor):
    """x: тензор (1, 1, H, W). Повертає (ймовірності класів, карта важливості H x W у [0, 1])."""
    saved = {}

    def hook(module, inputs, output):
        saved["features"] = output
        output.retain_grad()

    handle = model.features.register_forward_hook(hook)
    model.eval()
    with torch.enable_grad():
        logits = model(x)
        predicted = int(logits.argmax(1))
        model.zero_grad()
        logits[0, predicted].backward()    # градієнт логіта передбаченого класу
    handle.remove()

    features = saved["features"]
    weights = features.grad.mean((2, 3), keepdim=True)            # важливість кожного каналу
    cam = F.relu((weights * features).sum(1, keepdim=True))       # зважена сума карт ознак
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    probs = torch.softmax(logits, 1)[0].detach()
    return probs.numpy(), cam.numpy()
