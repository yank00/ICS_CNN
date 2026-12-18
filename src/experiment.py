"""Сценарії експерименту: пошук архітектури, фінальне навчання, вибір моделей за validation і вимір розгортання."""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, recall_score

from .baselines import BASELINE_LRS, BASELINES, DS_CNN, count_macs, mobilenet_v3_small
from .cuckoo import ALGORITHMS, MAIN_ALGORITHMS, ArchitectureProblem
from .data import ROOT, dataset_info, get_loaders
from .model import SearchedCNN, count_params
from .resources import count_resources
from .search_space import Architecture
from .storage import DB_PATH, ExperimentDB
from .train import measure_latency, predict, scores, set_seed, train_model

MODELS_DIR = os.path.join(ROOT, "results", "models")
CONSTRAINTS = {"params": 500_000, "macs": 50_000_000}

# ---- правило вибору, зафіксоване ДО фінального навчання
MACS_LIMIT = 10_000_000      # мережа для слабкого пристрою: не більше 10 млн MACs
PARAMS_LIMIT = 500_000       # і не більше 500 тис. параметрів (як в обмеженнях пошуку)
N_FINALISTS = 3              # однакова кількість фіналістів для кожного методу
FINAL_SEEDS = (0, 1, 2)
FINAL_EPOCHS = 40
SELECTION_RULE = (f"фіналісти: {N_FINALISTS} архітектури з найвищою proxy val bacc серед усіх оцінок методу, "
                  f"MACs <= {MACS_LIMIT / 1e6:.0f} млн і параметрів <= {PARAMS_LIMIT // 1000} тис.; "
                  f"архітектура: найвища середня val bacc за {len(FINAL_SEEDS)} seed; "
                  "чекпойнт: епоха з найкращою val bacc, seed з найкращою val bacc")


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


# ============================================================================ пошук
def run_search(algorithm="ICS", objectives=("error", "macs"), budget=60, pop_size=10, seed=0, epochs=8,
               batch_size=32, constraints=CONSTRAINTS, experiment=None, device="cpu", verbose=True):
    """Один запуск пошуку; усі оцінки пишуться в базу. Повертає run_id."""
    db = ExperimentDB()
    db.add_dataset("synth", dataset_info("synth"))
    loaders = get_loaders("synth", search=True, batch_size=batch_size, seed=seed)
    problem = ArchitectureProblem(make_evaluator(loaders, epochs, device, seed), objectives, constraints)
    run_id = db.add_run(algorithm, "synth", objectives, constraints, budget, pop_size, seed, epochs, device,
                        experiment=experiment)
    tag = f"[{algorithm} s{seed}]"

    def on_event(event):
        if event["event"] == "eval":
            db.add_evaluation(run_id, event)
            info = event["solution"].info
            if verbose and info["feasible"] and not info["cached"]:
                print(f"  {tag} [{event['n_trained']:3d}/{budget}] bacc={info['val_bacc']:.3f}  "
                      f"MACs={info['macs'] / 1e6:6.2f}M  HV={event['hv']:.3f}", flush=True)
        elif event["event"] == "generation":
            db.add_generation(run_id, event)

    start = time.time()
    search = ALGORITHMS[algorithm](problem, budget=budget, pop_size=pop_size, seed=seed, callback=on_event)
    archive = search.run()
    db.add_pareto(run_id, archive)
    db.finish_run(run_id, search_time_s=round(time.time() - start, 1))
    print(f"{tag} готово: HV={problem.hypervolume(archive):.4f}, {(time.time() - start) / 60:.1f} хв", flush=True)
    return run_id


def _init_worker(threads):
    torch.set_num_threads(threads)


def _search_task(kwargs):
    return run_search(**kwargs)


def run_compare(experiment, algorithms, seeds, workers=1, threads=2, **search_kwargs):
    """Усі пари (алгоритм, seed) з однаковим бюджетом. Однаковий seed = парний повтор (ті самі дані і
    початкові ваги). Вже завершені запуски цього експерименту пропускаються - запуск можна продовжити."""
    db = ExperimentDB()
    done = db.query("SELECT algorithm, seed FROM dim_run WHERE experiment=? AND status='finished'", (experiment,))
    done = set(zip(done.algorithm, done.seed))
    db.execute("UPDATE dim_run SET status='failed' WHERE experiment=? AND status='running'", (experiment,))
    tasks = [dict(algorithm=a, seed=s, experiment=experiment, verbose=workers == 1, **search_kwargs)
             for s in seeds for a in algorithms if (a, s) not in done]
    print(f"Експеримент {experiment}: виконано {len(done)}, залишилось {len(tasks)} запусків, "
          f"{workers} процес(и) по {threads} потоки", flush=True)
    if workers == 1:
        for t in tasks:
            run_search(**t)
        return
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(threads,)) as pool:
        futures = [pool.submit(_search_task, t) for t in tasks]
        for k, f in enumerate(as_completed(futures), 1):
            f.result()
            print(f"--- завершено {k}/{len(tasks)}", flush=True)


# ============================================================================ моделі
def build_model(model_name, arch_json, num_classes):
    if model_name == "MobileNetV3-Small":
        return mobilenet_v3_small(num_classes), None
    arch_dict = json.loads(arch_json)
    arch_dict["num_classes"] = num_classes
    arch = Architecture.from_dict(arch_dict)
    return SearchedCNN(arch), arch


def save_model(model, path, **extra):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), **extra}, path)


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("model_name") == "MobileNetV3-Small":
        model = mobilenet_v3_small(len(checkpoint["classes"]))
    else:
        model = SearchedCNN(Architecture.from_dict(checkpoint["arch"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def evaluate_on(model, loader, n_classes):
    y_true, y_pred = predict(model, loader)
    s = scores(y_true, y_pred)
    s["recall"] = recall_score(y_true, y_pred, labels=list(range(n_classes)), average=None, zero_division=0).tolist()
    s["confusion"] = confusion_matrix(y_true, y_pred, labels=list(range(n_classes))).tolist()
    return s


# ============================================================================ фіналісти
def select_finalists(experiment):
    """Правило вибору (зафіксоване наперед): для кожного основного методу - N_FINALISTS різних архітектур
    з найвищою proxy val bacc серед усіх його оцінок, що вкладаються в MACS_LIMIT і PARAMS_LIMIT."""
    db = ExperimentDB()
    ev = db.query("""
        SELECT r.algorithm AS method, e.arch_key, MAX(e.val_bacc) AS proxy_val_bacc, a.params, a.macs, a.arch_json
        FROM fact_evaluation e JOIN dim_run r USING(run_id) JOIN dim_architecture a USING(arch_key)
        WHERE r.experiment = ? AND r.status = 'finished' AND e.feasible = 1 AND e.cached = 0
        GROUP BY r.algorithm, e.arch_key""", (experiment,))
    rows = []
    for method in MAIN_ALGORITHMS:
        m = ev[(ev.method == method) & (ev.macs <= MACS_LIMIT) & (ev.params <= PARAMS_LIMIT)]
        m = m.sort_values(["proxy_val_bacc", "macs"], ascending=[False, True]).head(N_FINALISTS)
        if len(m) < N_FINALISTS:
            print(f"  УВАГА: у {method} лише {len(m)} архітектур в межах ліміту")
        for rank, r in enumerate(m.itertuples(), 1):
            row = {"experiment": experiment, "method": method, "rank": rank, "model_name": f"arch:{r.arch_key}",
                   "arch_key": r.arch_key, "proxy_val_bacc": r.proxy_val_bacc, "params": int(r.params),
                   "macs": int(r.macs)}
            db.insert("final_candidate", row)
            rows.append({**row, "arch_json": r.arch_json})
    return rows


def _final_task(task):
    """Повне навчання однієї моделі з одним seed на одному датасеті.
    task["probe"]=True - лише підбір learning rate: рахується тільки val, модель не зберігається."""
    info = dataset_info(task["dataset"])
    n_classes = len(info["classes"])
    record_as = task.get("record_as", task["model_name"])
    set_seed(task["seed"])
    loaders = get_loaders(task["dataset"], batch_size=64, seed=task["seed"])
    model, arch = build_model(task["model_name"], task["arch_json"], n_classes)
    result = train_model(model, loaders, epochs=task["epochs"], lr=task["lr"], progress=False)   # найкраща епоха за val
    val = evaluate_on(model, loaders["val"], n_classes)
    row = {"experiment": task["experiment"], "model_name": record_as, "arch_key": task.get("arch_key"),
           "dataset_id": task["dataset"], "seed": task["seed"], "epochs": task["epochs"],
           "params": count_params(model), "macs": count_macs(model),
           "val_acc": val["acc"], "val_bacc": val["bacc"], "val_f1": val["f1"], "train_time_s": result["train_time_s"]}
    if task.get("probe"):
        ExperimentDB().add_final(row)
        print(f"  підбір lr: {record_as:30s} val={val['bacc']:.3f}", flush=True)
        return row
    test = evaluate_on(model, loaders["test"], n_classes)
    hold = evaluate_on(model, loaders["holdout"], n_classes) if "holdout" in loaders else None
    main = hold or test           # фінальні метрики: відкладена вибірка (synth) або тест (NEU)
    safe = record_as.replace("arch:", "")
    path = os.path.join(MODELS_DIR, f"{task['experiment']}_{safe}_{task['dataset']}_s{task['seed']}.pt")
    extra = {"arch": arch.to_dict()} if arch is not None else {}
    save_model(model, path, model_name=task["model_name"], classes=info["classes"], dataset=task["dataset"],
               seed=task["seed"], lr=task["lr"], val=val["bacc"], history=result["history"], **extra)
    row.update({"test_acc": test["acc"], "test_bacc": test["bacc"], "test_f1": test["f1"],
                "holdout_acc": hold["acc"] if hold else None, "holdout_bacc": hold["bacc"] if hold else None,
                "holdout_f1": hold["f1"] if hold else None,
                "recall_json": json.dumps(main["recall"]), "confusion_json": json.dumps(main["confusion"]),
                "latency_ms": measure_latency(model), "model_path": path})
    ExperimentDB().add_final(row)
    print(f"  {task['dataset']:5s} {record_as[:22]:22s} s{task['seed']}  val={val['bacc']:.3f}  "
          f"{'holdout' if hold else 'test'}={main['bacc']:.3f}  ({result['train_time_s'] / 60:.1f} хв)", flush=True)
    return row


def _run_tasks(tasks, workers, threads):
    if workers == 1:
        return [_final_task(t) for t in tasks]
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(threads,)) as pool:
        return [f.result() for f in as_completed([pool.submit(_final_task, t) for t in tasks])]


def choose_baseline_lr(experiment, workers, threads, epochs=FINAL_EPOCHS):
    """Learning rate базових моделей: найкраща val bacc (synth, seed 0) серед BASELINE_LRS."""
    db = ExperimentDB()
    tasks = []
    for name in BASELINES:
        for lr in BASELINE_LRS:
            record_as = f"{name}@lr{lr:g}"
            if db.query("SELECT 1 FROM fact_final WHERE experiment=? AND model_name=?",
                        (experiment, record_as)).empty:
                tasks.append({"experiment": experiment, "model_name": name, "record_as": record_as, "probe": True,
                              "dataset": "synth", "seed": 0, "epochs": epochs, "lr": lr,
                              "arch_json": json.dumps(DS_CNN.to_dict())})
    _run_tasks(tasks, workers, threads)
    res = db.query("SELECT model_name, val_bacc FROM fact_final WHERE experiment=? AND model_name LIKE '%@lr%'",
                   (experiment,))
    best = {}
    for name in BASELINES:
        r = res[res.model_name.str.startswith(name + "@")]
        best[name] = float(r.loc[r.val_bacc.idxmax(), "model_name"].split("@lr")[1])
    return best


def final_train(experiment, datasets=("synth", "neu"), workers=1, threads=2, epochs=FINAL_EPOCHS, seeds=FINAL_SEEDS):
    """Повне навчання фіналістів усіх методів і базових моделей (кожна з FINAL_SEEDS).
    На NEU-CLS переноситься лише архітектура: ваги навчаються з нуля."""
    db = ExperimentDB()
    for d in datasets:
        db.add_dataset(d, dataset_info(d))
    finalists = select_finalists(experiment)
    print(f"Фіналісти ({SELECTION_RULE}):")
    for f in finalists:
        print(f"  {f['method']:12s} #{f['rank']}  proxy val={f['proxy_val_bacc']:.3f}  MACs={f['macs'] / 1e6:.2f}M  "
              f"params={f['params']}")
    print("Підбір learning rate базових моделей ...", flush=True)
    base_lr = choose_baseline_lr(experiment, workers, threads, epochs)
    print("  ", base_lr)
    models = {}
    for f in finalists:
        arch = json.loads(f["arch_json"])
        models[f["model_name"]] = {"arch_json": f["arch_json"], "lr": arch["lr"], "arch_key": f["arch_key"]}
    for name in BASELINES:
        models[name] = {"arch_json": json.dumps({**DS_CNN.to_dict(), "lr": base_lr[name]}), "lr": base_lr[name],
                        "arch_key": DS_CNN.key if name == "DS-CNN" else None}
        db.insert("final_candidate", {"experiment": experiment, "method": name, "rank": 1, "model_name": name,
                                      "arch_key": models[name]["arch_key"], "proxy_val_bacc": None,
                                      "params": None, "macs": None})
    done = db.query("SELECT model_name, dataset_id, seed FROM fact_final WHERE experiment=?", (experiment,))
    done = set(zip(done.model_name, done.dataset_id, done.seed))
    tasks = [{"experiment": experiment, "model_name": name, "dataset": d, "seed": s, "epochs": epochs, **m}
             for d in datasets for s in seeds for name, m in models.items() if (name, d, s) not in done]
    print(f"Фінальне навчання: {len(models)} моделей × {len(seeds)} seed × {len(datasets)} датасети, "
          f"залишилось {len(tasks)} навчань", flush=True)
    _run_tasks(tasks, workers, threads)
    choose_models(experiment, datasets)


def choose_models(experiment, datasets=("synth", "neu")):
    """Вибір за validation: для кожного методу - архітектура з найвищою середньою val bacc серед його
    фіналістів, чекпойнт - seed з найвищою val bacc. «Модель для розгортання» - найкраща за тим самим правилом
    серед фіналістів усіх методів, що вкладаються в ліміти. Тестові/відкладені дані у виборі не беруть участі."""
    db = ExperimentDB()
    cand = db.query("SELECT method, model_name FROM final_candidate WHERE experiment=?", (experiment,))
    fin = db.query("SELECT * FROM fact_final WHERE experiment=? AND model_name NOT LIKE '%@lr%'", (experiment,))
    for d in datasets:
        f = fin[fin.dataset_id == d]
        means = f.groupby("model_name").val_bacc.mean()
        groups = {m: g.model_name.tolist() for m, g in cand.groupby("method")}
        groups["Модель для розгортання"] = [n for n in cand[cand.method.isin(MAIN_ALGORITHMS)].model_name
                                            if n in means.index and
                                            f[f.model_name == n].macs.iloc[0] <= MACS_LIMIT and
                                            f[f.model_name == n].params.iloc[0] <= PARAMS_LIMIT]
        for method, names in groups.items():
            names = [n for n in names if n in means.index]
            if not names:
                continue
            best = means[names].idxmax()
            g = f[f.model_name == best]
            seed = int(g.loc[g.val_bacc.idxmax(), "seed"])
            db.insert("final_choice", {"experiment": experiment, "dataset_id": d, "method": method,
                                       "model_name": best, "seed": seed, "mean_val_bacc": float(means[best]),
                                       "rule": SELECTION_RULE})


def deploy_report(experiment, dataset="synth"):
    """Розмір INT8-ваг, точність до/після квантування, затримка і пам'ять для моделей, вибраних за validation.
    Запускається в одному процесі, коли інші розрахунки завершені (щоб затримка не спотворювалась)."""
    from .deploy import dequantized_copy, device_info, quantize_weights, rss_peak_delta_mb, weight_file_sizes
    db = ExperimentDB()
    ch = db.query("""SELECT c.method, c.model_name, c.seed, f.model_path FROM final_choice c JOIN fact_final f
                     ON f.experiment=c.experiment AND f.model_name=c.model_name AND f.dataset_id=c.dataset_id
                     AND f.seed=c.seed WHERE c.experiment=? AND c.dataset_id=?""", (experiment, dataset))
    loaders = get_loaders(dataset, batch_size=256)
    eval_set = "holdout" if "holdout" in loaders else "test"
    n_classes = len(dataset_info(dataset)["classes"])
    torch.set_num_threads(1)
    for r in ch.itertuples():
        model, ckpt = load_model(r.model_path)
        q, other = quantize_weights(model)
        fp32_kb, int8_kb = weight_file_sizes(model, q, other, os.path.join(ROOT, "results", "deploy"),
                                             f"{experiment}_{r.method}")
        res = count_resources(Architecture.from_dict(ckpt["arch"])) if "arch" in ckpt else None
        row = {"experiment": experiment, "method": r.method, "model_name": r.model_name, "seed": int(r.seed),
               "params": count_params(model), "macs": count_macs(model), "fp32_file_kb": round(fp32_kb, 2),
               "int8_file_kb": round(int8_kb, 2), "int8_estimate_kb": res["model_kb_int8"] if res else None,
               "latency_ms_1thread": round(measure_latency(model), 3),
               "rss_peak_delta_mb": rss_peak_delta_mb(model),
               "bacc_fp32": evaluate_on(model, loaders[eval_set], n_classes)["bacc"],
               "bacc_int8": evaluate_on(dequantized_copy(model, q), loaders[eval_set], n_classes)["bacc"],
               "eval_set": eval_set, "device_info": device_info()}
        db.insert("fact_deploy", row)
        print(f"  {r.method:24s} int8 {int8_kb:6.1f} КБ (fp32 {fp32_kb:6.1f})  bacc {row['bacc_fp32']:.3f} -> "
              f"{row['bacc_int8']:.3f}  затримка {row['latency_ms_1thread']:.2f} мс", flush=True)


def db_path():
    return DB_PATH
