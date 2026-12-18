"""
Базові моделі для порівняння з мережами, знайденими пошуком:
    DS-CNN            - вручну складена компактна мережа з depthwise-separable блоків;
    MobileNetV3-Small - відома мобільна архітектура (torchvision), навчається з нуля.
А також підрахунок MACs будь-якої моделі через forward hooks.
"""
import torch

from .search_space import Architecture, Stage

# вручну: stem 16 -> 3 стадії по 2 DS-блоки (32, 64, 96 каналів), як типова «маленька» мережа для мікроконтролерів
DS_CNN = Architecture(stem_channels=16, stages=[Stage("dsconv", 2, 32, 3, 1, False),
                                                Stage("dsconv", 2, 64, 3, 1, False),
                                                Stage("dsconv", 2, 96, 3, 1, False)], dropout=0.2, lr=5e-3)
BASELINES = ["DS-CNN", "MobileNetV3-Small"]
BASELINE_LRS = [3e-3, 1e-2]      # learning rate базових моделей вибирається за validation з цих значень


def mobilenet_v3_small(num_classes: int) -> torch.nn.Module:
    from torchvision.models import mobilenet_v3_small as mnv3
    model = mnv3(weights=None, num_classes=num_classes)
    # перший шар під 1 канал (зображення в відтінках сірого)
    model.features[0][0] = torch.nn.Conv2d(1, 16, 3, 2, 1, bias=False)
    return model


@torch.no_grad()
def count_macs(model: torch.nn.Module, input_shape=(1, 1, 64, 64)) -> int:
    """MACs згорток і повнозв'язних шарів (як і в аналітичному підрахунку для знайдених мереж)."""
    total = [0]

    def conv_hook(m, inp, out):
        total[0] += out.numel() // out.shape[0] * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def linear_hook(m, inp, out):
        total[0] += m.in_features * m.out_features

    handles = []
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, torch.nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
    was_training = model.training
    model.eval()
    model(torch.zeros(input_shape))
    model.train(was_training)
    for h in handles:
        h.remove()
    return int(total[0])
