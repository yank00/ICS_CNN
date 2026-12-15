"""Сценарії експерименту: пошук архітектури та фінальне навчання знайдених мереж."""
import json
import os

import torch
from sklearn.metrics import confusion_matrix

from .cuckoo import ALGORITHMS, ArchitectureProblem
from .data import ROOT, dataset_info, get_loaders
from .model import SearchedCNN, count_params
from .resources import count_resources
from .search_space import Architecture
from .storage import ExperimentDB
from .train import measure_latency, predict, scores, set_seed, train_model

MODELS_DIR = os.path.join(ROOT, "results", "models")
CONSTRAINTS = {"params": 500_000, "macs": 50_000_000}


def make_evaluator(loaders, epochs, device, seed):
    """Функція оцінки кандидата для пошуку: коротке навчання + час інференсу."""

    def evaluate(arch: Architecture) -> dict:
        model = SearchedCNN(arch)
        # перевірка, що підрахунок ресурсів відповідає реальній моделі
        assert count_params(model) == count_resources(arch)["params"]
        set_seed(seed)
        result = train_model(model, loaders, epochs=epochs, lr=arch.lr, device=device, restore_best=False,
                             progress=False)
        result["latency_ms"] = round(measure_latency(model), 4)
        return result

    return evaluate


def run_search(algorithm="ICS", objectives=("error", "macs"), budget=60, pop_size=10, seed=0, epochs=8,
               batch_size=32, constraints=CONSTRAINTS, experiment=None, device="cpu", verbose=True):
    """Один запуск пошуку; усі оцінки пишуться в базу. Повертає run_id."""
    db = ExperimentDB()
    db.add_dataset("synth", dataset_info("synth"))
    loaders = get_loaders("synth", search=True, batch_size=batch_size, seed=seed)
    problem = ArchitectureProblem(make_evaluator(loaders, epochs, device, seed), objectives, constraints)
    run_id = db.add_run(algorithm, "synth", objectives, constraints, budget, pop_size, seed, epochs, device,
                        experiment=experiment)

    def on_event(event):
        if event["event"] == "eval":
            db.add_evaluation(run_id, event)
            info = event["solution"].info
            if verbose and info["feasible"] and not info["cached"]:
                print(f"  [{event['n_trained']:3d}/{budget}] {event['phase']:7s} bacc={info['val_bacc']:.3f}  "
                      f"MACs={info['macs'] / 1e6:6.2f}M  params={info['params'] / 1e3:6.1f}k  | {info['arch_short']}")
        elif event["event"] == "generation":
            db.add_generation(run_id, event)
            if verbose:
                print(f"== {algorithm}, покоління {event['generation']}: HV={event['hv']:.4f}, "
                      f"фронт={event['archive_size']}, навчено {event['n_trained']}/{budget}")

    search = ALGORITHMS[algorithm](problem, budget=budget, pop_size=pop_size, seed=seed, callback=on_event)
    archive = search.run()
    db.add_pareto(run_id, archive)
    db.finish_run(run_id)
    return run_id


def save_model(model, arch, path, **extra):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"arch": arch.to_dict(), "state_dict": model.state_dict(), **extra}, path)


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = SearchedCNN(Architecture.from_dict(checkpoint["arch"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def final_train(run_id: int, dataset="synth", epochs=40, seeds=(0, 1, 2), batch_size=64, device="cpu"):
    """Повне навчання кожної мережі з фронту Парето запуску run_id і тест.
    Для NEU-CLS переноситься архітектура (вихідний шар під кількість класів NEU)."""
    db = ExperimentDB()
    info = dataset_info(dataset)
    db.add_dataset(dataset, info)
    front = db.query("""SELECT a.arch_key, a.arch_json, a.arch_short FROM pareto_member p
                        JOIN dim_architecture a USING(arch_key) WHERE p.run_id = ? ORDER BY a.macs""", (run_id,))
    for i, row in enumerate(front.itertuples()):
        arch_dict = json.loads(row.arch_json)
        arch_dict["num_classes"] = len(info["classes"])
        arch = Architecture.from_dict(arch_dict)
        for seed in seeds:
            set_seed(seed)
            loaders = get_loaders(dataset, batch_size=batch_size, seed=seed)
            model = SearchedCNN(arch)
            result = train_model(model, loaders, epochs=epochs, lr=arch.lr, device=device)
            y_true, y_pred = predict(model, loaders["test"], device)
            test = scores(y_true, y_pred)
            val = {"acc": result["val_acc"], "bacc": result["val_bacc"]}
            cm = confusion_matrix(y_true, y_pred, labels=list(range(len(info["classes"]))))
            latency = measure_latency(model)
            db.add_final(run_id, row.arch_key, dataset, seed, epochs, val, test, latency, result["train_time_s"],
                         cm.tolist())
            save_model(model, arch, os.path.join(MODELS_DIR, f"run{run_id}_{row.arch_key}_{dataset}_s{seed}.pt"),
                       classes=info["classes"], dataset=dataset, run_id=run_id, arch_key=row.arch_key, seed=seed,
                       test=test, history=result["history"])
            print(f"  [{i + 1}/{len(front)}] seed={seed}  test bacc={test['bacc']:.4f}  f1={test['f1']:.4f}"
                  f"  | {row.arch_short}")
