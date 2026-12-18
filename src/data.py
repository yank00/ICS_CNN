"""Завантаження датасетів у Dataset / DataLoader."""
import glob
import json
import os

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = {
    "synth": os.path.join(ROOT, "data", "SynthSteel-6"),
    "neu": os.path.join(ROOT, "data", "NEU-CLS-64"),
}


def dataset_info(name: str) -> dict:
    with open(os.path.join(DATASETS[name], "dataset_info.json"), encoding="utf-8") as f:
        return json.load(f)


def load_arrays(name: str, part: str = "main") -> dict:
    """Масиви з .npz файлу датасету.
    part="main"    - x_train, y_train, x_val, ... (основний файл);
    part="holdout" - x_holdout, y_holdout (нова відкладена вибірка, лише для фінальних метрик);
    part="dirty"   - train без очистки (для перевірки ефекту очистки)."""
    if part == "main":
        files = [f for f in glob.glob(os.path.join(DATASETS[name], "*.npz"))
                 if os.path.basename(f) not in ("holdout_64.npz", "dirty_64.npz")]
        path = files[0]
    else:
        path = os.path.join(DATASETS[name], f"{part}_64.npz")
        if not os.path.exists(path):
            return {}
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def standardize(images: np.ndarray, per_image: bool = True, mean: float = 0.5, std: float = 0.1) -> torch.Tensor:
    """uint8 (N, 64, 64) -> float тензор (N, 1, 64, 64).
    per_image=True: кожне зображення до середнього 0 і std 1 - прибирає різне освітлення кадрів і різницю камер.
    per_image=False: звичайна нормалізація одними mean/std для всього датасету."""
    x = torch.from_numpy(images.astype(np.float32) / 255.0).unsqueeze(1)
    if per_image:
        return (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1e-5)
    return (x - mean) / std


class SteelDataset(torch.utils.data.Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = False, per_image: bool = True,
                 mean: float = 0.5, std: float = 0.1):
        self.x = standardize(images, per_image, mean, std)
        self.y = torch.from_numpy(labels.astype(np.int64))
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.x[idx]
        if self.augment:
            # дефект не залежить від орієнтації: випадкові відображення і повороти на 90°
            if torch.rand(1) < 0.5:
                x = x.flip(-1)
            if torch.rand(1) < 0.5:
                x = x.flip(-2)
            x = torch.rot90(x, int(torch.randint(0, 4, (1,))), (1, 2))
        return x, self.y[idx]


def class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """Ваги класів для функції втрат: sqrt(1 / частота), нормовані до середнього 1."""
    counts = np.bincount(labels, minlength=n_classes)
    w = np.sqrt(len(labels) / (n_classes * counts))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def get_loaders(name: str = "synth", search: bool = False, batch_size: int = 32, seed: int = 0,
                per_image: bool = True, use_class_weights: bool = True, dirty: bool = False) -> dict:
    """
    search=True  -> навчання на малій підмножині train (для швидкої оцінки кандидатів у пошуку);
    search=False -> повний train.
    dirty=True   -> train без очистки (перевірка ефекту очистки), val/test - ті самі кадри без калібрування.
    Валідація і тест завжди повні. Якщо є відкладена вибірка, додається loader "holdout".
    """
    a = load_arrays(name, "dirty" if dirty else "main")
    info = dataset_info(name)
    if search and "x_search_train" in a:
        x_train, y_train = a["x_search_train"], a["y_search_train"]
    else:
        x_train, y_train = a["x_train"], a["y_train"]
    n_classes = len(info["classes"])
    norm = {"per_image": per_image, "mean": info["train_mean"], "std": info["train_std"]}
    generator = torch.Generator().manual_seed(seed)
    balanced = "class_weights" not in info     # на NEU класи збалансовані, ваги не потрібні
    loaders = {
        "train": torch.utils.data.DataLoader(SteelDataset(x_train, y_train, augment=True, **norm),
                                             batch_size=batch_size, shuffle=True, generator=generator),
        "val": torch.utils.data.DataLoader(SteelDataset(a["x_val"], a["y_val"], **norm), batch_size=256),
        "test": torch.utils.data.DataLoader(SteelDataset(a["x_test"], a["y_test"], **norm), batch_size=256),
        "classes": info["classes"],
        "class_weights": class_weights(y_train, n_classes) if use_class_weights and not balanced else None,
    }
    h = load_arrays(name, "holdout") if not dirty else {}
    if h:
        loaders["holdout"] = torch.utils.data.DataLoader(SteelDataset(h["x_holdout"], h["y_holdout"], **norm),
                                                         batch_size=256)
    return loaders
