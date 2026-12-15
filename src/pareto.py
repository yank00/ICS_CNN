"""Парето-домінування, crowding distance та гіпероб'єм (усі цілі мінімізуються)."""
import numpy as np


def dominates(a, b) -> bool:
    """a домінує b: не гірше за всіма цілями і краще хоча б за однією."""
    a, b = np.asarray(a), np.asarray(b)
    return bool(np.all(a <= b) and np.any(a < b))


def non_dominated_mask(F: np.ndarray) -> np.ndarray:
    F = np.asarray(F, dtype=float)
    mask = np.ones(len(F), dtype=bool)
    for i in range(len(F)):
        if np.any(np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)):
            mask[i] = False
    return mask


def non_dominated_sort(F: np.ndarray) -> list[np.ndarray]:
    """Розбиття на фронти (як у NSGA-II): фронт 0 - недоміновані точки і т.д."""
    F = np.asarray(F, dtype=float)
    left = np.arange(len(F))
    fronts = []
    while len(left):
        mask = non_dominated_mask(F[left])
        fronts.append(left[mask])
        left = left[~mask]
    return fronts


def crowding_distance(F: np.ndarray) -> np.ndarray:
    """Наскільки точка «самотня» на фронті; крайні точки = inf."""
    F = np.asarray(F, dtype=float)
    n, m = F.shape
    if n <= 2:
        return np.full(n, np.inf)
    dist = np.zeros(n)
    for j in range(m):
        order = np.argsort(F[:, j], kind="stable")
        span = F[order[-1], j] - F[order[0], j]
        dist[order[0]] = dist[order[-1]] = np.inf
        if span > 0:
            dist[order[1:-1]] += (F[order[2:], j] - F[order[:-2], j]) / span
    return dist


def hypervolume(F: np.ndarray, ref) -> float:
    """Гіпероб'єм: площа (об'єм), яку фронт «відсікає» до опорної точки ref."""
    F = np.asarray(F, dtype=float)
    ref = np.asarray(ref, dtype=float)
    F = F[np.all(F < ref, axis=1)] if len(F) else F
    if len(F) == 0:
        return 0.0
    F = F[non_dominated_mask(F)]
    if F.shape[1] == 1:
        return float(ref[0] - F[:, 0].min())
    if F.shape[1] == 2:
        F = F[np.argsort(F[:, 0])]
        hv, prev_y = 0.0, ref[1]
        for x, y in F:
            if y < prev_y:
                hv += (ref[0] - x) * (prev_y - y)
                prev_y = y
        return float(hv)
    # 3+ цілей: розрізаємо по останній координаті
    F = F[np.argsort(F[:, -1])]
    hv = 0.0
    for i in range(len(F)):
        z_next = F[i + 1, -1] if i + 1 < len(F) else ref[-1]
        if z_next > F[i, -1]:
            hv += hypervolume(F[: i + 1, :-1], ref[:-1]) * (z_next - F[i, -1])
    return float(hv)


def normalize(F: np.ndarray, objectives: list[str], bounds: dict) -> np.ndarray:
    """Нормалізація цілей у [0, 1]: похибка як є, ресурси - в log10."""
    F = np.array(F, dtype=float)
    for j, name in enumerate(objectives):
        lo, hi = bounds[name]
        if name == "error":
            F[:, j] = (F[:, j] - lo) / (hi - lo)
        else:
            F[:, j] = (np.log10(np.maximum(F[:, j], 1e-12)) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
    return F
