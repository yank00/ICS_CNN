"""
Прості ознаки зображень без навчання: згортка випадковими фільтрами + глобальний пулінг.
Потрібні для EDA (t-SNE) і для пошуку підозрілих міток (логістична регресія на цих ознаках).
"""
import numpy as np
from scipy import ndimage as ndi


def random_kernels(n=96, seed=0):
    rng = np.random.default_rng(seed)
    K = []
    for _ in range(n):
        s = int(rng.choice([3, 5, 7]))
        w = rng.normal(size=(s, s))
        w -= w.mean()
        w /= np.abs(w).sum()
        if rng.random() < 0.3:                      # розріджене (dilated) ядро
            W = np.zeros((2 * s - 1, 2 * s - 1))
            W[::2, ::2] = w
            w = W
        K.append(w)
    return K


def random_conv_features(X: np.ndarray, n_kernels=96, seed=0, batch=1000) -> np.ndarray:
    """X: (N,64,64) uint8 -> (N, 4*n_kernels) ознак. Кожне зображення попередньо стандартизується."""
    K = random_kernels(n_kernels, seed)
    out = []
    for i in range(0, len(X), batch):
        x = X[i:i + batch].astype(np.float32) / 255.0
        x = (x - x.mean((1, 2), keepdims=True)) / (x.std((1, 2), keepdims=True) + 1e-6)
        F = []
        for w in K:
            c = ndi.convolve(x, w[None].astype(np.float32), mode="reflect")
            flat = c.reshape(len(c), -1)
            F += [flat.max(1), flat.min(1), np.percentile(flat, 99, axis=1), (flat > 0.5).mean(1)]
        out.append(np.stack(F, 1))
    return np.concatenate(out)
