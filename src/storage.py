"""
Сховище результатів експериментів (SQLite), схема «зірка».

Таблиці фактів:   fact_evaluation (кожна оцінена мережа), fact_generation (стан пошуку по поколіннях),
                  fact_final (фінальне навчання і тест), pareto_member (фінальний фронт кожного запуску).
Таблиці вимірів:  dim_run (запуск пошуку), dim_architecture (архітектура і ресурси), dim_dataset.
"""
import json
import os
import sqlite3
import time

import pandas as pd

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "experiments.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS dim_dataset (
    dataset_id TEXT PRIMARY KEY, name TEXT, num_classes INTEGER, input_size INTEGER,
    n_train INTEGER, n_val INTEGER, n_test INTEGER, classes_json TEXT
);
CREATE TABLE IF NOT EXISTS dim_run (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT, finished_at TEXT, status TEXT,
    algorithm TEXT, dataset_id TEXT, objectives TEXT, constraints_json TEXT, budget INTEGER,
    pop_size INTEGER, seed INTEGER, proxy_epochs INTEGER, device TEXT, evaluator TEXT,
    params_json TEXT, experiment TEXT
);
CREATE TABLE IF NOT EXISTS dim_architecture (
    arch_key TEXT PRIMARY KEY, arch_short TEXT, arch_json TEXT, n_stages INTEGER, n_blocks INTEGER,
    n_layers INTEGER, stem_channels INTEGER, block_types TEXT, has_se INTEGER, dropout REAL, lr REAL,
    params INTEGER, macs INTEGER, mflops REAL, peak_act_kb REAL, model_kb REAL, model_kb_int8 REAL
);
CREATE TABLE IF NOT EXISTS fact_evaluation (
    eval_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, arch_key TEXT, eval_index INTEGER,
    generation INTEGER, phase TEXT, feasible INTEGER, violation REAL, cached INTEGER,
    val_acc REAL, val_bacc REAL, val_f1 REAL, error REAL, latency_ms REAL, train_time_s REAL,
    n_trained INTEGER, created_at TEXT
);
CREATE TABLE IF NOT EXISTS fact_generation (
    run_id INTEGER, generation INTEGER, n_trained INTEGER, n_evaluated INTEGER, n_infeasible INTEGER,
    archive_size INTEGER, hv REAL, elapsed_s REAL, PRIMARY KEY (run_id, generation)
);
CREATE TABLE IF NOT EXISTS pareto_member (
    run_id INTEGER, arch_key TEXT, val_acc REAL, val_bacc REAL, error REAL, latency_ms REAL,
    PRIMARY KEY (run_id, arch_key)
);
CREATE TABLE IF NOT EXISTS fact_final (
    final_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, arch_key TEXT, dataset_id TEXT,
    seed INTEGER, epochs INTEGER, val_acc REAL, val_bacc REAL, test_acc REAL, test_bacc REAL,
    test_f1 REAL, latency_ms REAL, train_time_s REAL, confusion_json TEXT, created_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_eval_run ON fact_evaluation(run_id);
CREATE INDEX IF NOT EXISTS ix_eval_arch ON fact_evaluation(arch_key);
CREATE INDEX IF NOT EXISTS ix_final_run ON fact_final(run_id, dataset_id);
CREATE INDEX IF NOT EXISTS ix_run_experiment ON dim_run(experiment);
"""


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


class ExperimentDB:
    def __init__(self, path: str = DB_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.con.executescript(SCHEMA)

    def execute(self, sql: str, params=()):
        cur = self.con.execute(sql, params)
        self.con.commit()
        return cur

    def query(self, sql: str, params=()) -> pd.DataFrame:
        return pd.read_sql_query(sql, self.con, params=params)

    # ---- виміри
    def add_dataset(self, dataset_id, info: dict):
        sizes = info.get("split_counts", {})
        self.execute("INSERT OR REPLACE INTO dim_dataset VALUES (?,?,?,?,?,?,?,?)",
                     (dataset_id, info.get("name", dataset_id), len(info["classes"]), info["image_size"][0],
                      sizes.get("train"), sizes.get("val"), sizes.get("test"), json.dumps(info["classes"])))

    def add_run(self, algorithm, dataset_id, objectives, constraints, budget, pop_size, seed, proxy_epochs,
                device, params=None, experiment=None) -> int:
        cur = self.execute(
            """INSERT INTO dim_run (started_at, status, algorithm, dataset_id, objectives, constraints_json, budget,
               pop_size, seed, proxy_epochs, device, evaluator, params_json, experiment)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (now(), "running", algorithm, dataset_id, ",".join(objectives), json.dumps(constraints), budget,
             pop_size, seed, proxy_epochs, device, "torch", json.dumps(params or {}), experiment))
        return cur.lastrowid

    def finish_run(self, run_id, status="finished"):
        self.execute("UPDATE dim_run SET finished_at=?, status=? WHERE run_id=?", (now(), status, run_id))

    def add_architecture(self, info: dict):
        a = info["arch"]
        stages = a["stages"]
        self.execute("INSERT OR IGNORE INTO dim_architecture VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            info["arch_key"], info["arch_short"], json.dumps(a), len(stages), info["n_blocks"], info["n_layers"],
            a["stem_channels"], ",".join(sorted({s["block"] for s in stages})), int(any(s["se"] for s in stages)),
            a["dropout"], a["lr"], info["params"], info["macs"], info["mflops"], info["peak_act_kb"],
            info["model_kb"], info["model_kb_int8"]))

    # ---- факти
    def add_evaluation(self, run_id, event: dict):
        info = event["solution"].info
        self.add_architecture(info)
        self.execute(
            """INSERT INTO fact_evaluation (run_id, arch_key, eval_index, generation, phase, feasible, violation,
               cached, val_acc, val_bacc, val_f1, error, latency_ms, train_time_s, n_trained, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (run_id, info["arch_key"], event["n_evaluated"], event["generation"], event["phase"],
             int(info["feasible"]), info["violation"], int(info["cached"]), info.get("val_acc"),
             info.get("val_bacc"), info.get("val_f1"), info.get("error"), info.get("latency_ms"),
             info.get("train_time_s"), event["n_trained"], now()))

    def add_generation(self, run_id, g: dict):
        self.execute("INSERT OR REPLACE INTO fact_generation VALUES (?,?,?,?,?,?,?,?)",
                     (run_id, g["generation"], g["n_trained"], g["n_evaluated"], g["n_infeasible"],
                      g["archive_size"], g["hv"], g["elapsed_s"]))

    def add_pareto(self, run_id, archive):
        for s in archive:
            self.add_architecture(s.info)
            self.execute("INSERT OR REPLACE INTO pareto_member VALUES (?,?,?,?,?,?)",
                         (run_id, s.info["arch_key"], s.info.get("val_acc"), s.info.get("val_bacc"),
                          s.info.get("error"), s.info.get("latency_ms")))

    def add_final(self, run_id, arch_key, dataset_id, seed, epochs, val: dict, test: dict, latency_ms,
                  train_time_s, confusion):
        self.execute(
            """INSERT INTO fact_final (run_id, arch_key, dataset_id, seed, epochs, val_acc, val_bacc, test_acc,
               test_bacc, test_f1, latency_ms, train_time_s, confusion_json, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (run_id, arch_key, dataset_id, seed, epochs, val["acc"], val["bacc"], test["acc"], test["bacc"],
             test["f1"], latency_ms, train_time_s, json.dumps(confusion), now()))
