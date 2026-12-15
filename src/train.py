"""Навчання, оцінка якості та вимір швидкодії моделі."""
import copy
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from tqdm.auto import tqdm


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


@torch.no_grad()
def predict(model, loader, device="cpu"):
    """Повертає (справжні мітки, передбачені мітки)."""
    model.eval()
    y_true, y_pred = [], []
    for inputs, labels in loader:
        outputs = model(inputs.to(device))
        y_true.append(labels.numpy())
        y_pred.append(outputs.argmax(1).cpu().numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


def scores(y_true, y_pred) -> dict:
    # класи незбалансовані, тому головна метрика - balanced accuracy (середній recall по класах)
    return {"acc": accuracy_score(y_true, y_pred),
            "bacc": balanced_accuracy_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred, average="macro")}


def train_model(model, loaders: dict, epochs: int, lr: float, weight_decay: float = 5e-4,
                label_smoothing: float = 0.05, device: str = "cpu", restore_best: bool = True,
                progress: bool = True) -> dict:
    """
    AdamW + OneCycle розклад learning rate, CrossEntropy з вагами класів і label smoothing.
    Після кожної епохи рахуємо balanced accuracy на валідації; якщо restore_best=True,
    в кінці повертаємо ваги найкращої епохи.
    """
    model.to(device)
    weights = loaders["class_weights"]
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device) if weights is not None else None,
                                        label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, epochs=epochs,
                                                    steps_per_epoch=len(loaders["train"]), pct_start=0.25)
    history = {"loss": [], "accuracy": [], "val_acc": [], "val_bacc": [], "val_f1": []}
    best_bacc, best_state = -1.0, None
    start = time.time()

    for epoch in tqdm(range(epochs), desc="Training epoch", leave=False, disable=not progress):
        model.train()
        total_loss, correct, n = 0.0, 0, 0
        for inputs, labels in loaders["train"]:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            n += len(labels)

        val = scores(*predict(model, loaders["val"], device))
        history["loss"].append(total_loss / n)
        history["accuracy"].append(correct / n)
        history["val_acc"].append(val["acc"])
        history["val_bacc"].append(val["bacc"])
        history["val_f1"].append(val["f1"])
        if val["bacc"] > best_bacc:
            best_bacc = val["bacc"]
            best_state = copy.deepcopy(model.state_dict()) if restore_best else None

    if restore_best and best_state is not None:
        model.load_state_dict(best_state)
    best = int(np.argmax(history["val_bacc"]))
    return {"history": history, "val_acc": history["val_acc"][best], "val_bacc": history["val_bacc"][best],
            "val_f1": history["val_f1"][best], "epochs": epochs, "train_time_s": round(time.time() - start, 2)}


@torch.no_grad()
def measure_latency(model, input_shape=(1, 64, 64), runs: int = 30) -> float:
    """Медіанний час обробки одного зображення на CPU в один потік (як на слабкому пристрої), мс."""
    model = model.to("cpu").eval()
    x = torch.randn(1, *input_shape)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    for _ in range(5):          # «прогрів»
        model(x)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t) * 1000)
    torch.set_num_threads(threads)
    return float(np.median(times))


def plot_learning_curves(history: dict, title: str = ""):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].plot(history["loss"], label="train loss")
    axs[0].set(xlabel="epoch", ylabel="loss", title="Функція втрат")
    axs[1].plot(history["accuracy"], label="train accuracy")
    axs[1].plot(history["val_acc"], label="val accuracy")
    axs[1].plot(history["val_bacc"], label="val balanced accuracy")
    axs[1].set(xlabel="epoch", ylabel="metric", title="Точність")
    for ax in axs:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    return fig
