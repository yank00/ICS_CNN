"""
Вимір того, що важливо для розгортання на слабкому пристрої:
    - фактичний розмір файлу ваг у float32 і в INT8 (квантування ваг по каналах, симетричне);
    - зміна точності після квантування ваг;
    - затримка на CPU в один потік;
    - приріст пам'яті процесу (RSS) під час інференсу.
Квантуються лише ваги (weight-only): активації та обчислення залишаються float32.
"""
import copy
import gc
import os
import platform

import numpy as np
import torch


def quantize_weights(model):
    """Повертає (словник int8-ваг і масштабів, словник решти float32-тензорів)."""
    q, other = {}, {}
    for name, t in model.state_dict().items():
        if not torch.is_floating_point(t):
            continue                       # лічильники BatchNorm не потрібні для інференсу
        t = t.detach().float().cpu()
        if t.dim() >= 2:                   # ваги згорток і лінійних шарів: масштаб для кожного вихідного каналу
            scale = t.abs().reshape(t.shape[0], -1).max(1).values.clamp(min=1e-8) / 127.0
            shape = (-1,) + (1,) * (t.dim() - 1)
            q[name] = (torch.round(t / scale.reshape(shape)).clamp(-127, 127).to(torch.int8), scale)
        else:
            other[name] = t
    return q, other


def dequantized_copy(model, q):
    """Копія моделі з вагами, відновленими з INT8 (щоб виміряти втрату точності)."""
    m = copy.deepcopy(model)
    state = m.state_dict()
    for name, (w, scale) in q.items():
        shape = (-1,) + (1,) * (w.dim() - 1)
        state[name] = w.float() * scale.reshape(shape)
    m.load_state_dict(state)
    return m.eval()


def write_raw(path, arrays):
    """Записує масиви підряд без службових даних і повертає розмір файлу в КБ."""
    with open(path, "wb") as f:
        for a in arrays:
            f.write(np.ascontiguousarray(a).tobytes())
    return os.path.getsize(path) / 1024


def weight_file_sizes(model, q, other, folder, name):
    os.makedirs(folder, exist_ok=True)
    fp32 = [t.detach().float().cpu().numpy() for t in model.state_dict().values() if torch.is_floating_point(t)]
    int8 = [w.numpy() for w, _ in q.values()] + [s.numpy() for _, s in q.values()] + [t.numpy() for t in other.values()]
    return (write_raw(os.path.join(folder, f"{name}_fp32.bin"), fp32),
            write_raw(os.path.join(folder, f"{name}_int8.bin"), int8))


@torch.no_grad()
def rss_peak_delta_mb(model, runs=30):
    """Наскільки зростає пам'ять процесу під час інференсу одного зображення (МБ). None, якщо немає psutil."""
    try:
        import psutil
    except ImportError:
        return None
    proc = psutil.Process()
    gc.collect()
    base = proc.memory_info().rss
    peak = base
    x = torch.randn(1, 1, 64, 64)
    model.eval()
    for _ in range(runs):
        model(x)
        peak = max(peak, proc.memory_info().rss)
    return (peak - base) / 2 ** 20


def device_info():
    return f"{platform.processor() or platform.machine()} | {platform.system()} {platform.release()} | " \
           f"torch {torch.__version__}"
